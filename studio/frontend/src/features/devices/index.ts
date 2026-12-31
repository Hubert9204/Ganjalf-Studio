// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: projects whose files stay on another computer of the user.

export { AddDeviceDialog } from "./add-device";
export { type Device, type DeviceProject, placeProject, removeDevice, renameDevice } from "./api";
export { type ChosenPlace, DevicePlacePicker } from "./place-picker";
export { OwnFoldersWatcher } from "./own-folders-watcher";
export { useOwnFolders } from "./in-browser/state";
export { ProjectDeviceCard, ProjectDeviceChip } from "./project-device";
export { useDeviceProject, useDevices } from "./use-devices";
