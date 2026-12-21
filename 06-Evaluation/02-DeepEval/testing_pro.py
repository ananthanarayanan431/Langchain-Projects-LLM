
from deepeval.metrics import AnswerRelevancyMetric
from langchain_community.callbacks.confident_callback import DeepEvalCallbackHandler
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import constant,os

os.environ['OPENAI_API_KEY']=constant.OPENAI_API_KEY

answer_relevancy=AnswerRelevancyMetric(threshold=0.5)

deepeval_callback=DeepEvalCallbackHandler(
    implementation_name="langchainQuickstart",
    metrics=[answer_relevancy],
)

# Completion models (text-davinci, gpt-3.5-turbo-instruct) are shut down, so this uses a chat model.
# gpt-6-luna accepts a temperature only with reasoning_effort="none".
llm=ChatOpenAI(
    model="gpt-6-luna",
    temperature=0.5,
    reasoning_effort="none",
    callbacks=[deepeval_callback],
    verbose=True,
)

output=llm.generate([[HumanMessage(content='What is the capital of India? (no bias at all)')]])
print(output)


print(answer_relevancy.is_successful())