# Reference only: the voice service code running on the owner box (not for merge)

Snapshot of the box's live runtime (older lineage, 30 s slices) so its live-only behaviour can be ported onto main: hedged same-provider chunk retries, content-free `wizard_voice_timing` logs, literal-uncertainty recovery, the env-gated private voice buffer, and a Tinfoil model allow-list that also accepts `whisper-large-v3-turbo`. Private dictionaries are excluded.
