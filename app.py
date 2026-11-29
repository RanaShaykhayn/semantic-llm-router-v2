import streamlit as st
from src.router_architecture import SemanticLLMRouter
from src.database import init_db, get_estimated_cost

init_db()


@st.cache_resource
def get_router():
    return SemanticLLMRouter()


st.title("🤖 Semantic LLM Router")
st.caption("⚠️ Do not enter sensitive data. Cached responses may be visible to other users.")
user_input = st.text_input("Ask a question...")

if st.button("Submit"):
    if not user_input.strip():
        st.warning("Please enter a question first.")
    else:
        try:
            result = get_router().execute_routing(user_input)
        except Exception:
            st.error("Failed to process the request. Please try again later.")
        else:
            st.write(f"**Route Used:** {result['route']}")
            st.write(f"**Response:** {result['response']}")
            st.write(f"**Money Saved:** ${result['money_saved']:.5f}")

            est_cost, sample_size = get_estimated_cost(result["route"])
            if est_cost is not None:
                st.info(f"💡 Average cost for this route: ${est_cost:.6f} (from {sample_size} requests in the last 10 minutes)")