"""Streamlit-интерфейс для RAG-помощника по ИС ГБУ БДД."""
import streamlit as st

from rag_core import answer, build_index, load_embedder, load_llm

EXAMPLE_QUESTIONS = [
    "Как отправить табель на согласование в отдел кадров?",
    "Что делать, если я ошибся с ручной правкой в табеле и хочу вернуть автоматическое значение?",
    "Как добавить сотрудника в смену, если он уже состоит в другой смене?",
    "Чем план-график отпусков отличается от фактического отпуска?",
    "Можно ли отправить заявку на отпуск, если период пересекается с уже существующим отпуском сотрудника?",
    "Куда загрузить сертификат после того, как сотрудник прошёл обучение?",
    "Что происходит с доверенностью после истечения срока действия?",
    "Кто может обновить налоговый статус (резидент/нерезидент) сотрудника?",
]


@st.cache_resource
def initialize():
    """Загружает модели и строит индекс один раз при старте приложения."""
    embedder = load_embedder()
    llm = load_llm()
    index = build_index("knowledge_base", embedder)
    return embedder, llm, index


def show_sources(fragments):
    """Раскрывающийся блок: из каких разделов инструкций взят ответ, с их текстом."""
    if fragments:
        with st.expander("📚 Источники"):
            for f in fragments:
                st.markdown(f"**{f['title']}** · `{f['source']}`")
                st.markdown(f["body"])
                st.divider()


st.title("🤖 Помощник по ИС ГБУ БДД")
st.caption("Задайте вопрос о работе с внутренней информационной системой")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Боковая панель: клик по примеру подставляет его как вопрос
clicked_example = None
with st.sidebar:
    st.header("Примеры вопросов")
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if st.button(example, key=f"example_{i}", use_container_width=True):
            clicked_example = example

embedder, llm, index = initialize()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("fragments"))

typed = st.chat_input("Например: Как отправить табель на согласование?")
prompt = typed or clicked_example

if prompt:
    previous_questions = [
        m["content"] for m in st.session_state.messages if m["role"] == "user"
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Ищу ответ в инструкциях..."):
            result = answer(prompt, index, embedder, llm, history=previous_questions)

        st.markdown(result["answer"])
        show_sources(result["fragments"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "fragments": result["fragments"],
        }
    )
