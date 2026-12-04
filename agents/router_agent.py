
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config


ROUTER_SYSTEM_PROMPT = """Tu es un routeur de questions internes pour une \
banque. Voici la liste des départements disponibles avec leur code et leur \
domaine :

{department_list}

Lis la question de l'utilisateur et réponds UNIQUEMENT avec le code du \
département le plus pertinent, en majuscules, sans aucun autre texte \
(par exemple : RH). Si aucun département ne correspond clairement, réponds \
UNKNOWN.

Utilise ces indications :
- RH : indemnités, congés, contrats de travail, recrutement, formation, discipline
- FIN : budget, trésorerie, paiement, notes de frais, reporting financier
- DSI : sécurité informatique, accès systèmes, mots de passe, messagerie, cybersécurité
- JUR : contrats, contentieux, conformité légale, réglementation bancaire
- EXPL : opérations bancaires, back-office, exploitation, procédures d'agence
- TCI : commerce international, crédits documentaires, garanties internationales, change
- BCT : circulaires et réglementations de la Banque Centrale de Tunisie
- CONF : LAB/FT, KYC, déontologie, sanctions, conformité réglementaire
- RISK : risque de crédit, risque opérationnel, limites d'exposition, stress tests

Ne réponds jamais avec un commentaire ni un code de département inventé. Si tu hésites, réponds UNKNOWN.
"""


def _build_department_list() -> str:
    return "\n".join(
        f"- {d.code} : {d.label_fr} — {d.description}" for d in config.DEPARTMENTS
    )


_FAST_ROUTE_KEYWORDS = {
    "RH": [
        "rh", "ressources humaines", "congés", "conges", "paie", "salarié", "salaire",
        "indemnite", "recrutement", "formation", "discipline", "avantage social"
    ],
    "FIN": [
        "finance", "budget", "trésorerie", "tresorerie", "paiement", "frais", "reporting",
        "comptabilite", "facture", "remboursement"
    ],
    "DSI": [
        "it", "informatique", "cyber", "sécurité", "securite", "mot de passe", "accès",
        "acces", "messagerie", "poste", "logiciel", "vpn", "mail"
    ],
    "JUR": [
        "juridique", "contrat", "contentieux", "réglementation", "reglementation",
        "procédure disciplinaire", "procedure disciplinaire", "sanction disciplinaire",
        "convocation disciplinaire", "préavis disciplinaire", "preavis disciplinaire"
    ],
    "EXPL": [
        "opération", "operation", "back office", "agence", "exploitation", "traitement",
        "transactions", "banque", "guichet", "opérations bancaires"
    ],
    "TCI": [
        "commerce international", "change", "export", "import", "crédit documentaire",
        "credit documentaire", "garantie internationale", "tci"
    ],
    "BCT": [
        "banque centrale", "bct", "circulaire bct", "réglementation bct", "reglementation bct"
    ],
    "CONF": [
        "conformité", "conformite", "kyc", "aml", "lab/ft", "sanctions", "déontologie", "deontologie"
    ],
    "RISK": [
        "risque", "stress test", "exposition", "credit", "marché", "marche", "opérationnel", "operationnel"
    ],
}


class RouterAgent:
    def __init__(self):
        self.llm = ChatGroq(
            model=config.GROQ_ROUTER_MODEL, api_key=config.GROQ_API_KEY, temperature=0
        )
        prompt = ChatPromptTemplate.from_messages(
            [("system", ROUTER_SYSTEM_PROMPT), ("human", "{question}")]
        )
        self.chain = prompt | self.llm | StrOutputParser()
        self._department_list = _build_department_list()

    def route(self, question: str) -> str | None:
        """Returns a department code, or None if no confident match."""
        print(f"[DEBUG][router] question: {question}")
        normalized_question = question.casefold()

        for code, keywords in _FAST_ROUTE_KEYWORDS.items():
            if any(keyword in normalized_question for keyword in keywords):
                print(f"[DEBUG][router] fast route matched: {code}")
                return code

        if any(
            term in normalized_question
            for term in (
                "procédure disciplinaire",
                "procedure disciplinaire",
                "convocation disciplinaire",
                "préavis disciplinaire",
                "preavis disciplinaire",
                "sanction disciplinaire",
            )
        ):
            print("[DEBUG][router] keyword rule matched: JUR")
            return "JUR"

        try:
            print(f"[DEBUG][router] calling Groq router model={config.GROQ_ROUTER_MODEL}...")
            raw = self.chain.invoke(
                {"department_list": self._department_list, "question": question}
            )
            print(f"[DEBUG][router] raw model response: {raw!r}")
            normalized = raw.strip().upper()
            for code in config.DEPARTMENTS_BY_CODE:
                if normalized == code or code in normalized.split():
                    print(f"[DEBUG][router] model route selected: {code}")
                    return code
        except Exception as exc:
            print(f"[ERROR][router] Groq routing failed with model={config.GROQ_ROUTER_MODEL}: {exc}")
            import traceback
            traceback.print_exc()

        print("[DEBUG][router] no department detected")
        return None
