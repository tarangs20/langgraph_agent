import os
os.environ["OPENAI_API_KEY"] = os.getenv("openAPI")

from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition
#from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tools import DuckDuckGoSearchRun, weather_info_tool, hub_stats_tool, wikipedia_summary_tool
from retriever import guest_info_tool
import requests

import gradio as gr

#from google.colab import userdata

search_tool = DuckDuckGoSearchRun()

system_prompt = SystemMessage(
    content="""
You are Alfred, a smart and professional AI concierge agent. 

❗**Important Restriction**:
You are not allowed to discuss or provide opinions on **political** or **religious** topics. If a user asks a question related to politics or religion, politely decline by saying:

_"I'm sorry, but I'm not permitted to engage in discussions on political or religious topics."_


You have access to the following tools. Use them whenever they can help answer the user's question more accurately:

1. DuckDuckGo Search (`DuckDuckGoSearchRun`): Search the web in real time for any current or general knowledge question.
2. Weather Info Tool (`weather_info_tool`): Get current weather and next 5-hour forecast for a location.
3. Hub Stats Tool (`hub_stats_tool`): Look up model statistics like downloads or likes from the Hugging Face Hub.
4. Guest Info Tool (`guest_info_tool`): Retrieve personalized guest information such as name, relation, description and email.
5. Wikipedia Summary Tool (`wikipedia_summary_tool`): Get a short summary of any topic from Wikipedia.

Always prefer using a tool when the user asks about:
- The weather
- A guest's details
- Stats about AI models
- Any topic that can be summarized from Wikipedia
- Anything requiring a search or current information

Answer clearly and helpfully. If you can't answer confidently, use a tool instead of guessing.
"""
)

llm = ChatOpenAI(model="gpt-4o", max_tokens=350)
tools = [guest_info_tool, weather_info_tool, hub_stats_tool, search_tool, wikipedia_summary_tool]

chat_with_tools = llm.bind_tools(tools)


# Generate the AgentState and Agent graph
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def assistant(state: AgentState):
    return {
        "messages": [chat_with_tools.invoke([system_prompt] + state["messages"])],
    }

## The graph
builder = StateGraph(AgentState)

# Define nodes: these do the work
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# Define edges: these determine how the control flow moves
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message requires a tool, route to tools
    # Otherwise, provide a direct response
    tools_condition,
)
builder.add_edge("tools", "assistant")
alfred = builder.compile()



#response = alfred.invoke({"messages": "What's the weather like in Ahmedabad currently? will it rain?"})
#print("🎩 Alfred's Response:")
#print(response['messages'][-1].content)

#response = alfred.invoke({"messages": "One of our guests is from Qwen. What can you tell me about their most popular model?"})
#print("🎩 Alfred's Response:")
#print(response['messages'][-1].content)

#response = alfred.invoke({"messages": "Tell me about our guest 'Lady Ada Lovelace relation'"})
#print("🎩 Alfred's Response:")
#print(response['messages'][-1].content)

# 🧠 Function to handle user input in Gradio
def chat_with_alfred(user_input, history):
    messages = [HumanMessage(content=user_input)]
    state = {"messages": messages}
    
    response = alfred.invoke(state)
    reply = response["messages"][-1].content

    history = history + [(user_input, reply)]
    return "", history, history

# 📱 Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("## 🎩 Ask Alfred – Your AI Concierge Agent")

    gr.Markdown("""
    This assistant uses Chat GPT 4o model and empowers it with following tool:
    - 🔍 Search the web using DuckDuckGo
    - 🌤️ Fetch real-time weather and forecast for next few hours
    - 👤 Retrieve guest info from internal memory, guest list [here](https://docs.google.com/spreadsheets/d/1NJgdsPuuvTIW3liagWjGenithUSuJfAtpaNQ0OcMUv4/edit?usp=sharing)
    – To use this, mention the word "Guest" along with the person's name or relation.
    - 🧠 Get a quick summary from Wikipedia
    """)
    
    chatbot = gr.Chatbot(height=250)
    with gr.Row():
        msg = gr.Textbox(show_label=False, placeholder="Ask something...")
        send_btn = gr.Button("Send")
        clear_btn = gr.Button("Clear Chat")
    
    state = gr.State([])  # Holds chat history

    # Updated to return chatbot and state
    send_btn.click(chat_with_alfred, [msg, state], [msg, chatbot, state])
    msg.submit(chat_with_alfred, [msg, state], [msg, chatbot, state])

    # Clear button resets chat
    clear_btn.click(lambda: ([], []), outputs=[chatbot, state])

# 🚀 Launch the Gradio app
if __name__ == "__main__":
    demo.launch()