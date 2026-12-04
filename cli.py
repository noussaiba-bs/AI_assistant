import sys
import config
from orchestrator import Orchestrator


def main() -> None:
    if not config.PINECONE_API_KEY or not config.GROQ_API_KEY:
        sys.exit(
            "Missing PINECONE_API_KEY or GROQ_API_KEY. Copy .env.example to .env "
            "and fill in your keys first."
        )

    print("Initialisation des agents (peut prendre quelques secondes)...")
    orchestrator = Orchestrator()
    user_id = input("Votre user_id > ").strip()
    try:
        user_id = orchestrator.sessions.validate_user_id(user_id)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"Prêt pour {user_id}. Tapez 'exit' pour quitter.\n")

    while True:
        question = input("Question > ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = orchestrator.ask(question, user_id=user_id)
        print(f"\n[Département : {result.department_label or 'non déterminé'}]")
        print(result.answer)
        if result.sources:
            print("\nSources :")
            for src in result.sources:
                print(f"  - Circulaire {src['circular_id']} : {src['objet']}")
        print()


if __name__ == "__main__":
    main()
