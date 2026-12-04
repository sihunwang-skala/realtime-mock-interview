import asyncio
from types import SimpleNamespace
from qa_lab.core.llm import OpenAILLM

def test_token_limit_follows_each_call_not_the_first_one():
    seen = []
    async def create(**kw):
        if kw.get("reasoning_effort") == "minimal": raise RuntimeError("unsupported value: reasoning_effort")
        seen.append(kw); return "ok"
    m = OpenAILLM.__new__(OpenAILLM); m.model = "fake-model"; m.c = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    OpenAILLM._probed.pop("fake-model", None)
    async def run():
        await m._create([], 5); await m._create([], 350)
    asyncio.run(run())
    assert [k["max_completion_tokens"] for k in seen] == [160, 1400]
    assert all(k["reasoning_effort"] == "low" for k in seen)
