# Adapter status

The trained Gemma SFT weights are **not included** in this handoff yet. `STATUS.json`
is an explicit missing-artifact record, not an adapter or a Git LFS pointer.

The recorded checkpoint is `gemma4-response-only-41946735/final_adapter` on the
original Cambridge server. Its actual size and SHA-256 remain unknown because
the server artifact has not been retrieved. Do not substitute the unrelated local
Qwen adapter for this Gemma checkpoint.

Once RDS access and authentication are available, an authorized user can run
`fetch_adapter.sh` from the parent directory. Keep the original complete adapter
directory, including its configuration, together.

For GitHub transfer, use `publish_adapter_release.sh` after checking its size.
That helper uses a release asset rather than committing large model weights into
ordinary Git. It creates a bundle and a checksum manifest. No release or weight
asset has been created by this handoff.
