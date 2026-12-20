# Creative Studio: regression fix for soundtrack persistence

The director previously generated voice tracks but had no representation for
a soundtrack. Direct OTIO edits were lost when the pipeline reconstructed
the storyboard before quality control or delivery.

The storyboard now accepts an optional music object: a registered audio
asset, its source offset, timeline offset, duration and linear gain. It is
validated before approval, displayed in the approval panel and included in
the approval fingerprint. Existing storyboards without music retain their
fingerprints. Assembly emits the soundtrack alongside narration, including
after resuming or rebuilding the timeline. Soundtrack-only production no
longer skips the sound phase.

Tests cover validation, approval invalidation, repeated assembly, OTIO
round-trip, and an actual synthetic FFmpeg video with audible music only in
the expected interval. The focused soundtrack tests and frontend typecheck
passed. Full OS-sandbox integration must still be verified in CI and on
supported hosts; the local sandbox could not complete its host socket probe.

This fix does not imply completion of the full M8 acceptance criteria.
