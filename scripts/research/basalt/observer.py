"""Local *server* observer run identically for both vanilla and patched builds.

Reuse the real Basalt tokenizer / request settlement. Never detokenize then
retokenize a response to infer token IDs. No network outside 127.0.0.1.
"""

import json
import os
import runpy
import sys
from pathlib import Path


def main():
    spool = Path(os.environ["WEIGHTLAB_OBSERVER"])
    sys.path.insert(0, str(Path.cwd()))
    from serve.api import logprobs
    from serve.service_finish import ServiceFinish

    ids = []
    scores = []
    pick = logprobs.token
    finish = ServiceFinish._finish_request

    def observed(tid, parsed):
        value = pick(tid, parsed)
        ids.append(int(tid))
        scores.append(getattr(value, "lp", None))
        return value

    # service_finish imports the engine before this call. Replace the three
    # already bound aliases, not only the definition in serve.api.logprobs.
    from serve.engine import process_batch, process_control, process_solo

    for mod in (process_batch, process_solo, process_control):
        if mod.logprob_token is not pick:
            raise RuntimeError("Basalt observer ABI changed")
        mod.logprob_token = observed

    def settled(self, st, path, **kw):
        answer = finish(self, st, path, **kw)
        last = kw["last"] or {}
        info = {
            k: last.get(k)
            for k in ("hits", "lookups", "offloaded", "file_reads", "drafts_offered", "drafts_accepted")
        }
        info.update(
            token_ids=ids,
            logprobs=scores,
            prompt_tokens=len(kw["ids"]),
            output_tokens=kw["n"],
            timings=answer,
            finish=kw["finish"],
            ttft_ms=(st["first_token"] - st["started"]) * 1000 if st.get("first_token") else None,
        )
        # The callback finishes before the HTTP result arrives on this single-slot server.
        with spool.open("x") as f:
            json.dump(info, f, allow_nan=False)
        ids.clear()
        scores.clear()
        return answer

    ServiceFinish._finish_request = settled
    runpy.run_module("serve.server", run_name="__main__")


if __name__ == "__main__":
    main()
