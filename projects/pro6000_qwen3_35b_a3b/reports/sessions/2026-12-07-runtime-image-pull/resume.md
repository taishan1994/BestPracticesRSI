# Resume procedure

1. Verify the current Docker pull session is still live; if it completed, inspect `registry-1.docker.io/vllm/vllm-openai:qwen4` and capture its digest. If the pull handle is gone and the image tag is absent, inspect Docker's latest error/output before retrying.
2. Check GPU 0 free memory/utilization and the model symlink, then run the guarded `configs/serve-qwen4-gpu0.sh` script from `/home/gob001915/pro6000_qwen3_35b_a3b`.
3. Save the serving command, digest, server log, API smoke output, and GPU telemetry under a new `runs/<run-id>/` directory. Do not mark a dashboard iteration as successful unless the service was actually observed.
4. Run the frozen baseline matrix. Keep raw JSON and logs; summarize only computed metrics. Production SLA is unknown, so report absolute measurements only.
5. For any failed launch or quality gate, stop the candidate, preserve its run folder and failure diagnosis, and return to the last verified checkpoint. Do not remove the model cache or other containers.
