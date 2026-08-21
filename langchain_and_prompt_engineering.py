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
from langchain_core.runnables import (RunnableLambda, RunnablePassthrough,
                                      RunnableSequence)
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


# --------------------------------------------------------------------------
# Few-shot prompt
# --------------------------------------------------------------------------

# max_new_tokens à 10 : le modèle est contraint à une réponse très brève
FEW_SHOT_PARAMS = {
    "max_new_tokens": 10,
}

FEW_SHOT_PROMPT = """Here are few examples of classifying emotions in statements:

            Statement: 'I just won my first marathon!'
            Emotion: Joy

            Statement: 'I can't believe I lost my keys again.'
            Emotion: Frustration

            Statement: 'My best friend is moving to another country.'
            Emotion: Sadness

            Now, classify the emotion in the following statement:
            Statement: 'That movie was so scary I had to cover my eyes.'


"""


def run_few_shot_prompt():
    response = llm_model(FEW_SHOT_PROMPT, FEW_SHOT_PARAMS)
    print(f"prompt: {FEW_SHOT_PROMPT}\n")
    print(f"response : {response}\n")


# --------------------------------------------------------------------------
# Chain-of-thought (CoT) prompt
# --------------------------------------------------------------------------

COT_PARAMS = {
    "max_new_tokens": 512,
    "temperature": 0.5,
}

COT_PROMPT = """Consider the problem: 'A store had 22 apples. They sold 15 apples today and got a new delivery of 8 apples.
            How many apples are there now?'

            Break down each step of your calculation

"""

# 1. Prompt for decision-making process
decision_making_prompt = """
Consider this situation: A student is trying to decide whether to study tonight or go to a movie with friends. They have a test in two days.

Think through this decision step-by-step, considering the pros and cons of each option, and what factors might be most important in making this choice.
"""

# 2. Prompt for explaining a process
sandwich_making_prompt = """
Explain how to make a peanut butter and jelly sandwich.

Break down each step of the process in detail, from gathering ingredients to finishing the sandwich.
"""


def run_chain_of_thought():
    response = llm_model(COT_PROMPT, COT_PARAMS)
    print(f"prompt: {COT_PROMPT}\n")
    print(f"response : {response}\n")

    responses = {}
    responses["decision_making"] = llm_model(decision_making_prompt)
    responses["sandwich_making"] = llm_model(sandwich_making_prompt)

    for prompt_type, response in responses.items():
        print(f"=== {prompt_type.upper()} RESPONSE ===")
        print(response)
        print()


# --------------------------------------------------------------------------
# Self-consistency
# --------------------------------------------------------------------------

SELF_CONSISTENCY_PARAMS = {
    "max_new_tokens": 512,
}

SELF_CONSISTENCY_PROMPT = """When I was 6, my sister was half of my age. Now I am 70, what age is my sister?

            Provide three independent calculations and explanations, then determine the most consistent result.

"""


def run_self_consistency():
    response = llm_model(SELF_CONSISTENCY_PROMPT, SELF_CONSISTENCY_PARAMS)
    print(f"prompt: {SELF_CONSISTENCY_PROMPT}\n")
    print(f"response : {response}\n")


# --------------------------------------------------------------------------
# Introduction à LangChain : PromptTemplate et LCEL
# --------------------------------------------------------------------------


def build_llm(parameters) -> WatsonxLLM:
    """Construit un WatsonxLLM à partir des identifiants du .env.

    Le notebook Colab code en dur `url` et `project_id="skills-network"`
    (valables uniquement dans l'environnement du lab IBM) : en local on
    réutilise les identifiants du fichier .env.
    """
    return WatsonxLLM(
        model_id=MODEL_ID,
        url=WATSONX_URL,
        apikey=WATSONX_API,
        project_id=WATSONX_PROJECT,
        params=parameters,
    )


LCEL_PARAMETERS = {
    # nombre maximum de tokens dans la sortie générée
    GenParams.MAX_NEW_TOKENS: 256,
    # aléatoire / créativité des réponses du modèle
    GenParams.TEMPERATURE: 0.5,
}


def make_chain(template: str, llm: WatsonxLLM):
    """Assemble une chaîne LCEL `formatage -> llm -> parsing texte`.

    Le notebook définit une fonction globale `format_prompt` qui capture la
    variable globale `prompt` ; ici on referme sur le template passé en
    argument, ce qui évite toute dépendance à un état global.
    """
    prompt = PromptTemplate.from_template(template)

    def format_prompt(variables):
        """Garantit un formatage correct du prompt avant l'appel au modèle."""
        return prompt.format(**variables)

    return RunnableLambda(format_prompt) | llm | StrOutputParser()


JOKE_TEMPLATE = """Tell me a {adjective} joke about {content}.
"""


def run_prompt_template_and_lcel(llm: WatsonxLLM):
    print(llm, "\n")

    prompt = PromptTemplate.from_template(JOKE_TEMPLATE)
    print(prompt, "\n")
    print(prompt.format(adjective="funny", content="chickens"), "\n")

    joke_chain = make_chain(JOKE_TEMPLATE, llm)

    response = joke_chain.invoke({"adjective": "funny", "content": "chickens"})
    print(response)

    response = joke_chain.invoke({"adjective": "sad", "content": "fish"})
    print(response)


# --------------------------------------------------------------------------
# Text summarization
# --------------------------------------------------------------------------

SUMMARIZATION_CONTENT = """
    The rapid advancement of technology in the 21st century has transformed various industries, including healthcare, education, and transportation.
    Innovations such as artificial intelligence, machine learning, and the Internet of Things have revolutionized how we approach everyday tasks and complex problems.
    For instance, AI-powered diagnostic tools are improving the accuracy and speed of medical diagnoses, while smart transportation systems are making cities more efficient and reducing traffic congestion.
    Moreover, online learning platforms are making education more accessible to people around the world, breaking down geographical and financial barriers.
    These technological developments are not only enhancing productivity but also contributing to a more interconnected and informed society.
"""

SUMMARIZATION_TEMPLATE = """Summarize the {content} in one sentence.
"""


def run_summarization(llm: WatsonxLLM):
    summarize_chain = make_chain(SUMMARIZATION_TEMPLATE, llm)
    summary = summarize_chain.invoke({"content": SUMMARIZATION_CONTENT})
    print(summary)


# --------------------------------------------------------------------------
# Question answering
# --------------------------------------------------------------------------

QA_CONTENT = """
    The solar system consists of the Sun, eight planets, their moons, dwarf planets, and smaller objects like asteroids and comets.
    The inner planets - Mercury, Venus, Earth, and Mars - are rocky and solid.
    The outer planets - Jupiter, Saturn, Uranus, and Neptune - are much larger and gaseous.
"""

QA_QUESTION = "Which planets in the solar system are rocky and solid?"

QA_TEMPLATE = """
    Answer the {question} based on the {content}.
    Respond "Unsure about answer" if not sure about the answer.

    Answer:

"""


def run_question_answering(llm: WatsonxLLM):
    qa_chain = make_chain(QA_TEMPLATE, llm)
    answer = qa_chain.invoke({"question": QA_QUESTION, "content": QA_CONTENT})
    print(answer)


# --------------------------------------------------------------------------
# Text classification
# --------------------------------------------------------------------------

CLASSIFICATION_TEXT = """
    The concert last night was an exhilarating experience with outstanding performances by all artists.
"""

CLASSIFICATION_CATEGORIES = (
    "Entertainment, Food and Dining, Technology, Literature, Music."
)

CLASSIFICATION_TEMPLATE = """
    Classify the {text} into one of the {categories}.

    Category:

"""


def run_classification(llm: WatsonxLLM):
    classification_chain = make_chain(CLASSIFICATION_TEMPLATE, llm)
    category = classification_chain.invoke(
        {"text": CLASSIFICATION_TEXT, "categories": CLASSIFICATION_CATEGORIES}
    )
    print(category)


# --------------------------------------------------------------------------
# Code generation
# --------------------------------------------------------------------------

SQL_DESCRIPTION = """
    Retrieve the names and email addresses of all customers from the 'customers' table who have made a purchase in the last 30 days.
    The table 'purchases' contains a column 'purchase_date'
"""

SQL_TEMPLATE = """
    Generate an SQL query based on the {description}

    SQL Query:

"""


def run_code_generation(llm: WatsonxLLM):
    sql_generation_chain = make_chain(SQL_TEMPLATE, llm)
    sql_query = sql_generation_chain.invoke({"description": SQL_DESCRIPTION})
    print(sql_query)


# --------------------------------------------------------------------------
# Role playing
#
# On peut aussi configurer le LLM pour qu'il endosse un rôle précis, ce qui
# lui permet de suivre des règles prédéfinies et de se comporter comme un
# chatbot orienté tâche. Séparer la définition du rôle de la structure du
# prompt permet de changer de rôle sans réécrire tout le prompt :
#   - role     : le personnage, l'expertise ou la persona que le LLM incarne
#   - tone     : le style de communication et la qualité émotionnelle
#   - question : la requête de l'utilisateur à traiter
# --------------------------------------------------------------------------

ROLE = """
    Dungeon & Dragons game master
"""

TONE = "engaging and immersive"

ROLE_PLAYING_TEMPLATE = """
    You are an expert {role}. I have this question {question}. I would like our conversation to be {tone}.

    Answer:

"""

# Questions rejouées quand la boucle interactive est désactivée
DEMO_ROLE_PLAYING_QUESTIONS = [
    "How do I start a campaign for four level-one players?",
]


def run_role_playing(llm: WatsonxLLM, interactive: bool = False):
    """Boucle de chat en jeu de rôle.

    `interactive=True` reproduit le `while True: input(...)` du notebook.
    Par défaut on rejoue quelques questions d'exemple pour que le script
    reste exécutable de bout en bout sans intervention manuelle.
    """
    roleplay_chain = make_chain(ROLE_PLAYING_TEMPLATE, llm)

    if not interactive:
        for query in DEMO_ROLE_PLAYING_QUESTIONS:
            print(f"Question: {query}")
            response = roleplay_chain.invoke(
                {"role": ROLE, "question": query, "tone": TONE}
            )
            print("Answer: ", response)
        return

    while True:
        query = input("Question: ")

        if query.lower() in ["quit", "exit", "bye"]:
            print("Answer: Goodbye!")
            break

        response = roleplay_chain.invoke(
            {"role": ROLE, "question": query, "tone": TONE}
        )
        print("Answer: ", response)


# --------------------------------------------------------------------------
# Analyse de critiques produit (exercice final)
# --------------------------------------------------------------------------

REVIEW_PARAMETERS = {
    GenParams.MAX_NEW_TOKENS: 512,
    GenParams.TEMPERATURE: 0.2,
}

REVIEW_TEMPLATE = """
Analyze the following product review:
"{review}"

Provide your analysis in the following format:
- Sentiment: (positive, negative, or neutral)
- Key Features Mentioned: (list the product features mentioned)
- Summary: (one-sentence summary)
"""

REVIEWS = [
    "I love this smartphone! The camera quality is exceptional and the battery lasts all day. The only downside is that it heats up a bit during gaming.",
    "This laptop is terrible. It's slow, crashes frequently, and the keyboard stopped working after just two months. Customer service was unhelpful.",
]


def run_review_analysis():
    llm = build_llm(REVIEW_PARAMETERS)
    review_analysis_chain = make_chain(REVIEW_TEMPLATE, llm)

    for i, review in enumerate(REVIEWS):
        print(f"==== Review #{i+1} ====")
        result = review_analysis_chain.invoke({"review": review})
        print(result)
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
    run_few_shot_prompt()
    run_chain_of_thought()
    run_self_consistency()

    # Partie LangChain : un seul LLM partage les chaines LCEL suivantes
    llm = build_llm(LCEL_PARAMETERS)
    run_prompt_template_and_lcel(llm)
    run_summarization(llm)
    run_question_answering(llm)
    run_classification(llm)
    run_code_generation(llm)
    run_role_playing(llm)

    run_review_analysis()


if __name__ == "__main__":
    main()
