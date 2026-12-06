import os
import aiohttp
from typing import List, Union, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
from typing import Dict, Any
from dotenv import load_dotenv, find_dotenv

from mas_framework.llm.format import Message
from mas_framework.llm.price import cost_count
from mas_framework.llm.llm import LLM
from mas_framework.llm.llm_registry import LLMRegistry
from mas_framework.utils.globals import PromptTokens, CompletionTokens, ReasoningTokens, APICalls


load_dotenv(find_dotenv(usecwd=True) or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env")), override=False)
MINE_BASE_URL = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""
MINE_API_KEY = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or ""
from openai import OpenAI, AsyncOpenAI


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
async def achat(
        model: str,
        msg: List[Dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = 0.2,
        num_comps: Optional[int] = 1,
):
    client = AsyncOpenAI(base_url=MINE_BASE_URL, api_key=MINE_API_KEY)
    enable_thinking = os.getenv("ENABLE_THINKING", "false").lower() == "true"
    eff_temp = float(os.getenv("LLM_TEMPERATURE", str(temperature if temperature is not None else 0.2)))
    eff_max_tokens = int(os.getenv("LLM_MAX_TOKENS", str(max_tokens))) if (max_tokens is not None or os.getenv("LLM_MAX_TOKENS")) else None
    model_l = model.lower()
    use_thinking_flag = ("qwen3" in model_l or "qwen-flash" in model_l or "qwen-plus" in model_l or "qwen-max" in model_l)
    extra_body = {"enable_thinking": enable_thinking} if use_thinking_flag else None
    msg_dicts = [{"role": m.role, "content": m.content} if hasattr(m, "role") else m for m in msg]
    chat_completion = await client.chat.completions.create(
        messages=msg_dicts,
        model=model,
        max_tokens=eff_max_tokens,
        temperature=eff_temp,
        extra_body=extra_body,
    )

    APICalls.instance().value += 1
    if getattr(chat_completion, "usage", None) is not None:
        PromptTokens.instance().value += int(chat_completion.usage.prompt_tokens or 0)
        CompletionTokens.instance().value += int(chat_completion.usage.completion_tokens or 0)
        details = getattr(chat_completion.usage, "completion_tokens_details", None)
        if details is not None:
            ReasoningTokens.instance().value += int(getattr(details, "reasoning_tokens", 0) or 0)

    response = chat_completion.choices[0].message.content
    return response


@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = int(os.getenv("LLM_MAX_TOKENS", str(self.DEFAULT_MAX_TOKENS)))
        if temperature is None:
            temperature = float(os.getenv("LLM_TEMPERATURE", str(self.DEFAULT_TEMPERATURE)))
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS

        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat(self.model_name, messages, max_tokens=max_tokens, temperature=temperature, num_comps=num_comps)

    def gen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        pass