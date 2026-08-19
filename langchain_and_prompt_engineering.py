"""LangChain & Prompt Engineering - labo IBM RAG and Agentic AI.

Portage local du notebook Colab `LangchainAndPromtEngineering.ipynb`.
Les identifiants watsonx sont lus depuis le fichier .env (jamais en clair ici).
"""

import os
import warnings
from typing import Optional

from dotenv import load_dotenv
# IBM WatsonX imports
from ibm_watsonx_ai.foundation_models import Model
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from langchain.chains import \
    LLMChain  # Still using this for backward compatibility
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.pydantic_v1 import SecretStr
from langchain_core.runnables import RunnablePassthrough, RunnableSequence
from langchain_ibm import WatsonxLLM

warnings.filterwarnings("ignore")

# Charge le fichier .env dans les variables d'environnement
load_dotenv()


def get_env(nom: str) -> Optional[str]:
    """Retourne la variable d'environnement `nom` (None si absente ou vide)."""
    return os.getenv(nom) or None


def require_env(nom: str) -> str:
    """Comme get_env(), mais garantit un `str` et lève une erreur si absente.

    WatsonxLLM déclare `project_id: str` (non Optional) : lui passer un
    `Optional[str]` provoque une erreur de type.
    """
    valeur = get_env(nom)
    if valeur is None:
        raise RuntimeError(
            f"La variable d'environnement {nom} est absente ou vide : "
            "vérifie le fichier .env du projet."
        )
    return valeur


def get_secret_env(nom: str) -> Optional[SecretStr]:
    """Retourne la variable d'environnement `nom` encapsulée dans un SecretStr.

    WatsonxLLM déclare `url` et `apikey` en `Optional[SecretStr]` : le SecretStr
    masque la valeur dans les logs, les tracebacks et les repr() du modèle.
    Renvoie None si la variable est absente ou vide.
    """
    valeur = get_env(nom)
    return SecretStr(valeur) if valeur else None


# Identifiants watsonx lus depuis le .env (jamais écrits en clair dans le code)
WATSONX_URL: Optional[SecretStr] = get_secret_env("WATSONX_URL")
WATSONX_API: Optional[SecretStr] = get_secret_env("WATSONX_API")
# project_id est déclaré `str` (et non Optional[SecretStr]) par WatsonxLLM
WATSONX_PROJECT: str = require_env("WATSONX_PROJECT")

if not all((WATSONX_URL, WATSONX_API)):
    raise RuntimeError(
        "Le fichier .env doit définir WATSONX_URL et WATSONX_API."
    )

MODEL_ID = "ibm/granite-4-h-small"

DEFAULT_PARAMS = {
    "max_new_tokens": 256,
    "min_new_tokens": 0,
    "temperature": 0.5,
    "top_p": 0.2,
    "top_k": 1,
}

# Paramètres utilisés pour les essais de prompts
PROMPT_PARAMS = {
    "max_new_tokens": 128,
    "min_new_tokens": 10,
    "temperature": 0.5,
    "top_p": 0.2,
    "top_k": 1,
}


def llm_model(prompt_txt, params=None):
    """Envoie un prompt au modèle Granite via WatsonxLLM et retourne la réponse."""
    default_params = dict(DEFAULT_PARAMS)

    if params:
        default_params.update(params)

    # Create LLM directly
    granite_llm = WatsonxLLM(
        model_id=MODEL_ID,
        url=WATSONX_URL,
        apikey=WATSONX_API,
        project_id=WATSONX_PROJECT,
        params=default_params,
    )

    return granite_llm.invoke(prompt_txt)


# --------------------------------------------------------------------------
# Expérimente 3 prompts basiques afin de comparer les réponses
# --------------------------------------------------------------------------

BASIC_PROMPTS = [
    "The future of artificial intelligence is",
    "Once upon a time in a distant galaxy",
    "The benefits of sustainable energy include",
]


def run_basic_prompts():
    for prompt in BASIC_PROMPTS:
        response = llm_model(prompt, PROMPT_PARAMS)
        print(f"prompt: {prompt}\n")
        print(f"response : {response}\n")


# --------------------------------------------------------------------------
# Zero-shot prompt
# --------------------------------------------------------------------------

ZERO_SHOT_PROMPT = """Classifie les éléments suivants en vrai ou faux:
            'La tour Eiffel se situe à Berlin'

            Réponse:
"""


def run_zero_shot_prompt():
    response = llm_model(ZERO_SHOT_PROMPT, PROMPT_PARAMS)
    print(f"prompt: {ZERO_SHOT_PROMPT}\n")
    print(f"response : {response}\n")


# 1. Prompt for Movie Review Classification
movie_review_prompt = """
Classez la critique de film suivante comme « positive » ou « négative ».

Critique : « J'ai été extrêmement déçu par ce film. L'intrigue était prévisible, le jeu d'acteur était médiocre et les effets spéciaux semblaient bon marché. Je ne peux recommander cela à personne ».

Classification :
"""

# 2. Prompt for Climate Change Paragraph Summarization
climate_change_prompt = """
Résumez le paragraphe suivant sur le changement climatique en deux phrases maximum.

Paragraphe : « Le changement climatique fait référence à des changements à long terme dans les températures et les modèles météorologiques. Ces changements sont peut-être naturels, mais depuis les années 1800, les activités humaines ont été le principal moteur du changement climatique, principalement en raison de la combustion de combustibles fossiles comme le charbon, le pétrole et le gaz, qui produisent des gaz emprisonnant la chaleur. Les conséquences du changement climatique incluent des sécheresses plus fréquentes et plus graves, des tempêtes et des vagues de chaleur, la montée du niveau des mers, la fonte des glaciers et le réchauffement des océans qui peuvent avoir un impact direct sur la biodiversité, l'agriculture et la santé humaine ».

Summary :
"""

# 3. Prompt for English to Spanish Translation
translation_prompt = """
Traduisez la phrase anglaise suivante en espagnol.

English: "I would like to order a coffee with milk and two sugars, please."

Spanish:
"""


def run_zero_shot_tasks():
    responses = {}
    responses["movie_review"] = llm_model(movie_review_prompt)
    responses["climate_change"] = llm_model(climate_change_prompt)
    responses["translation"] = llm_model(translation_prompt)

    for prompt_type, response in responses.items():
        print(f"=== {prompt_type.upper()} RESPONSE ===")
        print(response)
        print()


# --------------------------------------------------------------------------
# One-shot prompts
# --------------------------------------------------------------------------

# 1. One-shot prompt for formal email writing
formal_email_prompt = """
Voici un exemple d'e-mail formel demandant des informations :

Objet : Demande concernant les spécifications du produit pour le modèle XYZ-100

Chère équipe du support client,

J'espère que vous allez bien. Je vous écris pour demander des spécifications détaillées pour votre produit modèle XYZ-100. Plus précisément, je suis intéressé à en apprendre davantage sur ses dimensions, les exigences de puissance et la compatibilité avec des accessoires tiers.

Pourriez-vous fournir ces informations dès que possible ? De plus, j'apprécierais toute la documentation ou les manuels d'utilisation disponibles que vous pourriez partager.

Merci pour votre aide dans cette affaire.

Cordialement,
John Smith

---

Maintenant, veuillez écrire un courriel formel au bureau des admissions d'une université pour demander des informations sur la date limite de candidature et les documents requis pour le programme de maîtrise en informatique :

"""

# 2. One-shot prompt for simplifying technical concepts
technical_concept_prompt = """
Voici un exemple d'explication d'un concept technique en termes simples :

Concept technique : Blockchain

Explication simple : Une blockchain est comme un cahier numérique dont beaucoup de gens ont des copies. Lorsque quelqu'un écrit une nouvelle entrée dans ce carnet, la copie de chacun est mise à jour. Une fois que quelque chose est écrit, il ne peut pas être effacé ou changé, et tout le monde peut voir qui a écrit quoi. Cela le rend utile pour enregistrer des informations importantes qui doivent être sécurisées et faire confiance à tout le monde.

---

Maintenant, veuillez expliquer le concept technique suivant en termes simples :

Concept technique : apprentissage automatique
Explication simple :
"""

# 3. One-shot prompt for keyword extraction
keyword_extraction_prompt = """
Voici un exemple d'extraction de mots-clés à partir d'une phrase :

Phrase : « L'informatique en nuage offre aux entreprises flexibilité, évolutivité et rentabilité pour leurs besoins en infrastructure informatique. »
Mots-clés : cloud computing, flexibilité, évolutivité, rentabilité, infrastructure informatique

---

Maintenant, veuillez extraire les principaux mots-clés de la phrase suivante :

Phrase : « Les pratiques d'agriculture durable se concentrent sur la biodiversité, la santé des sols, la conservation de l'eau et la réduction des intrants chimiques. »
Mots-clés :
"""


def run_one_shot_prompts():
    responses = {}
    responses["formal_email"] = llm_model(formal_email_prompt)
    responses["technical_concept"] = llm_model(technical_concept_prompt)
    responses["keyword_extraction"] = llm_model(keyword_extraction_prompt)

    for prompt_type, response in responses.items():
        print(f"=== {prompt_type.upper()} RESPONSE ===")
        print(response)
        print()


def main():
    print(f"WATSONX_URL set to: {os.environ.get('WATSONX_URL')}")
    print(f"WATSONX_PROJECT set to: {os.environ.get('WATSONX_PROJECT')}")
    print("WATSONX_API chargée depuis .env (non affichée)\n")

    # Valeurs d'exemple des paramètres de génération acceptés par watsonx
    print(GenParams().get_example_values(), "\n")

    run_basic_prompts()
    run_zero_shot_prompt()
    run_zero_shot_tasks()
    run_one_shot_prompts()


if __name__ == "__main__":
    main()
