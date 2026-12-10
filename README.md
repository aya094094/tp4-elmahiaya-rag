# TP 4 de El Mahi Aya - RAG avec LangChain4j

Tests pour paramétrer le RAG avec LangChain4j et l'API de Gemini (une classe par test, chacune avec une méthode `main`).

## Configuration

- Clé de l'API de Gemini dans la variable d'environnement `GEMINI_KEY`.
- Clé de Tavily (test 5) dans la variable d'environnement `TAVILY_KEY`.
- Le support de cours `rag.pdf` doit être copié dans `src/main/resources` (il n'est pas publié dans ce dépôt).

## Tests

| Classe | Test |
|---|---|
| `RagNaif` | Test 1 : RAG naïf avec les étapes explicites, logging, affichage des segments et des scores |
| `TestTransformationQuestion` | Test 2 : transformation de la question avec un `CompressingQueryTransformer` |
| `TestRoutage` | Test 3 : routage entre 2 sources avec un `LanguageModelQueryRouter` (`rag.pdf` et `rabat.txt`) |
| `TestPasDeRag` | Test 4 : `QueryRouter` personnalisé pour ne pas faire de RAG si la question ne porte pas sur l'IA |
| `TestAvecWeb` | Test 5 : RAG avec le PDF et la recherche sur le Web (Tavily), et routage pour le bonus |

Pour chaque conversation, taper `fin` pour arrêter.
