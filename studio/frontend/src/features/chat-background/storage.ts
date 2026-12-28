// SPDX-License-Identifier: AGPL-3.0-only
import Dexie from "dexie";
import { useEffect } from "react";
import { create } from "zustand";
import { accountDatabaseName } from "@/lib/account-transition";
// Straight from the store: the settings barrel imports this feature.
// eslint-disable-next-line no-restricted-imports
import { getPalette, usePalette, whenPaletteSettled } from "@/features/settings/stores/theme-store";
import { automaticPicture } from "./automatic";
import { TINT_VERSION } from "./tint";
import {
	DEFAULT_ADJUSTMENTS,
	sanitizeAdjustments,
	type ChatBackgroundValue,
	type BackgroundAdjustments,
	type BackgroundError,
} from "./model";

export const useBackgroundStore = create<{
	value: ChatBackgroundValue | null;
	error: BackgroundError | null;
	ready: boolean;
	busy: boolean;
}>(() => ({ value: null, error: null, ready: false, busy: false }));
let database: Dexie | undefined;
let account = "";
let revision = 0;
let patchRevision = 0;
// The last choice of a picture: an upload, the automatic one or none. What a newer one overtook is dropped.
let uploadTicket = 0;
let committed: ChatBackgroundValue | null = null;
// Kept with the image it describes: another tab can replace the stored one while this one still shows its own.
let committedSha: string | null = null;
let writes: Promise<unknown> = Promise.resolve();
let hydration: Promise<void> | undefined;
export type BackgroundSyncState = {
	updatedAt: number | null;
	sha256: string | null;
	dirty: boolean;
};
const CLEAN_SYNC: BackgroundSyncState = {
	updatedAt: null,
	sha256: null,
	dirty: false,
};
let onLocalChange: (() => void) | null = null;
export function setBackgroundChangeListener(listener: (() => void) | null) {
	onLocalChange = listener;
}
export function backgroundRevision(): number {
	return revision;
}
export async function readBackgroundSync(): Promise<BackgroundSyncState> {
	const table = currentDatabase().table("backgrounds");
	const row = await table.get("sync");
	return {
		...CLEAN_SYNC,
		...(row?.state ?? {}),
		sha256: committedSha,
	};
}
/** Whose background this is: what was started for one account is not finished for another. */
export function backgroundAccount(): string {
	currentDatabase();
	return account;
}
export async function writeBackgroundSync(
	patch: Partial<Omit<BackgroundSyncState, "sha256">>,
	owner: string = backgroundAccount(),
): Promise<void> {
	const db = currentDatabase();
	if (owner === account) await putSync(db, patch);
}
async function putSync(
	db: Dexie,
	patch: Partial<Omit<BackgroundSyncState, "sha256">>,
): Promise<void> {
	const table = db.table("backgrounds");
	const row = await table.get("sync");
	const { sha256: _sha, ...state } = { ...CLEAN_SYNC, ...(row?.state ?? {}), ...patch };
	await table.put({ id: "sync", state });
}
export async function recordUploadedImage(
	blob: Blob,
	sha256: string | null,
): Promise<void> {
	const db = currentDatabase();
	const write = writes.then(async () => {
		if (committed?.blob !== blob) return;
		await db.table("backgrounds").put({ id: "current", value: committed, sha256 });
		if (db === database) committedSha = sha256;
	});
	writes = write.catch(() => undefined);
	await write;
}
function currentDatabase() {
	const name = accountDatabaseName("unsloth-chat-background");
	if (!database || account !== name) {
		database?.close();
		account = name;
		revision++;
		// Nor does a picture that was being read or made for the account before go to this one.
		uploadTicket++;
		database = new Dexie(name);
		database.version(1).stores({ backgrounds: "id" });
		hydration = undefined;
		committed = null;
		committedSha = null;
		writes = Promise.resolve();
		useBackgroundStore.setState({
			value: null,
			error: null,
			ready: false,
			busy: false,
		});
	}
	return database;
}
// The picture everyone starts with, in the colour of the theme, until they choose their own or remove it. Until
// something about it is changed nothing is saved or sent, so it never counts as the user's choice.
export function isDefaultBackground(value: ChatBackgroundValue | null): boolean {
	return value?.automatic === true && !committed;
}
/** The picture for the theme in use. Kept in this account's store: it is there at once the next time. */
async function pictureNow(db: Dexie, settled: boolean): Promise<Blob> {
	const table = db.table("backgrounds");
	const kept = await table.get("automatic").catch(() => undefined);
	const isKept = () => kept?.palette === getPalette() && kept.version === TINT_VERSION;
	// The colour of this browser can still be that of who was here before: it waits for the account's own.
	if (!settled && !isKept()) await whenPaletteSettled();
	if (isKept() && kept.blob instanceof Blob) return kept.blob;
	const palette = getPalette();
	const blob = await automaticPicture(palette);
	if (!isKept())
		await table
			.put({
				id: "automatic",
				palette,
				version: TINT_VERSION,
				...(palette !== "standard" && { blob }),
			})
			.catch(() => undefined);
	return blob;
}
export async function automaticBackground(
	adjustments: Partial<BackgroundAdjustments> = DEFAULT_ADJUSTMENTS,
	settled = true,
): Promise<ChatBackgroundValue> {
	const blob = await pictureNow(currentDatabase(), settled);
	return { ...sanitizeAdjustments(adjustments), automatic: true, blob };
}
async function loadDefault(db: Dexie): Promise<ChatBackgroundValue | null> {
	try {
		// A sync row means this browser already saw a choice, a removal included.
		if (await db.table("backgrounds").get("sync")) return null;
		return await automaticBackground(DEFAULT_ADJUSTMENTS, false);
	} catch {
		return null;
	}
}
/** After a change of theme: only the automatic picture follows it, and nothing is saved or sent for that. */
export async function followPalette(): Promise<void> {
	const db = currentDatabase();
	await hydrateBackground();
	if (!useBackgroundStore.getState().value?.automatic) return;
	const palette = getPalette();
	const blob = await pictureNow(db, true).catch(() => null);
	if (!blob || db !== currentDatabase() || palette !== getPalette()) return;
	const value = useBackgroundStore.getState().value;
	if (!value?.automatic || value.blob === blob) return;
	if (committed?.automatic) committed = { ...committed, blob };
	useBackgroundStore.setState({ value: { ...value, blob } });
}
export function hydrateBackground(): Promise<void> {
	const db = currentDatabase();
	if (!hydration) {
		const ticket = revision;
		hydration = db
			.table("backgrounds")
			.get("current")
			.then(async (row) => {
				if (ticket !== revision) return;
				const own: ChatBackgroundValue | null =
					row?.value?.blob instanceof Blob
						? { ...sanitizeAdjustments(row.value), blob: row.value.blob }
						: row?.value?.automatic === true
							? await automaticBackground(row.value, false)
							: null;
				if (ticket !== revision) return;
				committed = own;
				committedSha =
					committed && typeof row?.sha256 === "string" ? row.sha256 : null;
				const value = committed ?? (row ? null : await loadDefault(db));
				if (ticket !== revision) return;
				useBackgroundStore.setState({ value, ready: true });
			})
			.catch(() => {
				if (ticket === revision)
					useBackgroundStore.setState({ error: "storage", ready: true });
			});
	}
	return hydration;
}
export function useChatBackground() {
	const { palette } = usePalette();
	useEffect(() => {
		void hydrateBackground();
	}, []);
	// biome-ignore lint/correctness/useExhaustiveDependencies: the palette is the trigger.
	useEffect(() => {
		void followPalette();
	}, [palette]);
	return useBackgroundStore();
}
export function setBackgroundError(error: BackgroundError) {
	useBackgroundStore.setState({ error });
}
export function clearBackgroundError(error: BackgroundError) {
	if (useBackgroundStore.getState().error === error)
		useBackgroundStore.setState({ error: null });
}
async function persist(
	value: ChatBackgroundValue | null,
	optimistic: boolean,
	fromServer?: Partial<BackgroundSyncState>,
): Promise<boolean> {
	const db = currentDatabase();
	const ticket = ++revision;
	if (optimistic) {
		patchRevision = ticket;
		useBackgroundStore.setState({ value, error: null });
	}
	const write = writes.then(async () => {
		// A patch is skipped only for a newer patch: both keep the image and its sha256.
		if (ticket !== revision && (fromServer || (optimistic && patchRevision === revision && db === database))) return;
		const sameImage = Boolean(value && committed && value.blob === committed.blob);
		const sha256 = fromServer ? (fromServer.sha256 ?? null) : sameImage ? committedSha : null;
		// The automatic picture is made from the theme, so only that it is automatic is kept.
		if (value?.automatic) {
			const { blob: _blob, ...kept } = value;
			await db.table("backgrounds").put({ id: "current", value: kept, sha256: null });
		} else if (value) await db.table("backgrounds").put({ id: "current", value, sha256 });
		else await db.table("backgrounds").delete("current");
		if (db === database) {
			committed = value;
			committedSha = value ? sha256 : null;
		}
		await putSync(
			db,
			fromServer
				? { updatedAt: fromServer.updatedAt ?? null, dirty: false }
				: { dirty: true },
		);
	});
	writes = write.catch(() => undefined);
	try {
		await write;
		// Saved where it belongs; what is shown now, and sent, is of another account.
		if (db !== currentDatabase()) return false;
		if (ticket === revision)
			useBackgroundStore.setState({ value, error: null, ready: true });
		if (!fromServer) onLocalChange?.();
		// The theme can have changed while this was being saved.
		if (value?.automatic) void followPalette();
		return true;
	} catch {
		if (db === currentDatabase() && ticket === revision)
			useBackgroundStore.setState({
				value: committed,
				error: "storage",
				ready: true,
			});
		return false;
	}
}
export function applyServerBackground(
	value: ChatBackgroundValue | null,
	sync: Pick<BackgroundSyncState, "updatedAt" | "sha256">,
	expectedRevision: number,
): Promise<boolean> {
	// Asked first: another account is another revision.
	currentDatabase();
	if (expectedRevision !== revision) return Promise.resolve(false);
	return persist(value, false, sync);
}
export function patchBackground(patch: Partial<BackgroundAdjustments>) {
	const value = useBackgroundStore.getState().value;
	if (value)
		void persist(
			{ ...value, ...sanitizeAdjustments({ ...value, ...patch }) },
			true,
		);
}
export function beginBackgroundUpload() {
	currentDatabase();
	useBackgroundStore.setState({ busy: true, error: null });
	return ++uploadTicket;
}
/** Resolves false when a newer upload took over or the image could not be stored. */
export async function finishBackgroundUpload(
	ticket: number,
	value: ChatBackgroundValue,
): Promise<boolean> {
	currentDatabase();
	if (ticket !== uploadTicket) return false;
	const stored = await persist(value, false);
	if (ticket === uploadTicket) useBackgroundStore.setState({ busy: false });
	return stored;
}
export function failBackgroundUpload(ticket: number, error: BackgroundError) {
	if (ticket === uploadTicket)
		useBackgroundStore.setState({ busy: false, error });
}
/** Back to the picture that goes with the theme. False when it could not, or when something was chosen since. */
export async function restoreAutomaticBackground(
	adjustments: Partial<BackgroundAdjustments> = DEFAULT_ADJUSTMENTS,
): Promise<boolean> {
	currentDatabase();
	const ticket = ++uploadTicket;
	const overtaken = () => {
		currentDatabase();
		return ticket !== uploadTicket;
	};
	useBackgroundStore.setState({ busy: false });
	try {
		const value = await automaticBackground(adjustments);
		return overtaken() ? false : await persist(value, false);
	} catch {
		if (!overtaken()) useBackgroundStore.setState({ error: "storage" });
		return false;
	}
}
/** No picture at all, which is a choice too. */
export async function resetChatBackground(): Promise<boolean> {
	currentDatabase();
	uploadTicket++;
	useBackgroundStore.setState({ busy: false });
	return persist(null, false);
}
