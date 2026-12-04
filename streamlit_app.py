import streamlit as st

from auth import AuthStore
from orchestrator import Orchestrator
from user_sessions import UserSessionStore


@st.cache_resource(show_spinner=False)
def get_orchestrator() -> Orchestrator:
    return Orchestrator()


@st.cache_resource(show_spinner=False)
def get_auth_store() -> AuthStore:
    return AuthStore()


def load_history(store: UserSessionStore, user_id: str) -> list[dict]:
    try:
        return store.get_history(user_id)
    except ValueError:
        return []


def main() -> None:
    st.set_page_config(page_title="Assistant IA de conformité et d’intelligence réglementaire ", page_icon="BFT", layout="wide")
    st.title("Assistant IA de conformité et d’intelligence réglementaire ")


    auth_store = get_auth_store()

    if "auth_token" not in st.session_state:
        st.session_state.auth_token = None
    if "authenticated_user" not in st.session_state:
        st.session_state.authenticated_user = None

    if not st.session_state.authenticated_user:
        login_tab, register_tab = st.tabs(["Connexion", "Inscription"])
        with login_tab:
            with st.form("login_form"):
                login_id = st.text_input("user_id", key="login_id")
                login_password = st.text_input("Mot de passe", type="password")
                submitted = st.form_submit_button("Se connecter")
            if submitted:
                try:
                    token = auth_store.authenticate(login_id, login_password)
                    st.session_state.auth_token = token
                    st.session_state.authenticated_user = login_id.strip()
                    st.session_state.history = []
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        with register_tab:
            with st.form("register_form"):
                register_id = st.text_input("Choisir un user_id")
                register_password = st.text_input("Choisir un mot de passe", type="password")
                register_confirmation = st.text_input("Confirmer le mot de passe", type="password")
                submitted = st.form_submit_button("Créer le compte")
            if submitted:
                try:
                    auth_store.register(register_id, register_password, register_confirmation)
                    st.success("Compte créé. Vous pouvez maintenant vous connecter.")
                except ValueError as exc:
                    st.error(str(exc))
        st.stop()

    try:
        orchestrator = get_orchestrator()
    except Exception as exc:
        st.error(f"Impossible d'initialiser l'assistant : {exc}")
        st.stop()

    user_id = st.session_state.authenticated_user

    with st.sidebar:
        st.header("Session utilisateur")
        if "history" not in st.session_state:
            st.session_state.history = load_history(orchestrator.sessions, user_id)

        st.write(f"Connecté : **{user_id}**")
        if st.button("Se déconnecter"):
            auth_store.logout(st.session_state.auth_token)
            for key in ("auth_token", "authenticated_user", "history"):
                st.session_state.pop(key, None)
            st.rerun()

        if st.button("Effacer mon historique"):
            try:
                orchestrator.sessions.clear_history(user_id)
                st.session_state.history = []
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            label = turn.get("department_label") or "Departement non determine"
            st.caption(label)
            st.write(turn["answer"])

    question = st.chat_input("Posez votre question")
    if not question:
        return

    try:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Recherche en cours..."):
                result = orchestrator.ask(question, user_id=user_id)
            st.caption(result.department_label or "Departement non determine")
            st.write(result.answer)
            if result.sources:
                with st.expander("Sources"):
                    for source in result.sources:
                        st.write(
                            f"{source.get('circular_id', '?')} - "
                            f"{source.get('objet') or 'Objet non renseigne'}"
                        )
        st.session_state.history = orchestrator.sessions.get_history(user_id)
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Erreur pendant le traitement : {exc}")


if __name__ == "__main__":
    main()
