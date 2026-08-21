from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from server.src.service.llm.chain.base import BaseChainBuilder
from server.src.service.llm.prompt_templates.system_prompt import SYSTEM_PROMPT


class SimpleChainBuilder(BaseChainBuilder):
    r"""Build a simple chain that uses a system prompt and a user prompt.

    The chain is composed of:
    - A system prompt
    - A user prompt
    - A model
    - An output parser
    """

    def build(self, model: BaseChatModel) -> Runnable[dict, str]:
        prompt = ChatPromptTemplate.from_messages(
            [
                ('system', SYSTEM_PROMPT),
                ('user', '{input}'),
            ]
        )
        return prompt | model | StrOutputParser()
