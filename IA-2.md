# Utilisation de l'IA - TP4 RAG

El Mahi Aya


## Utilisation 1 - Récupération des embeddings

### Problème rencontré

Dans le premier test, il faut récupérer les embeddings des segments pour les enregistrer dans le magasin. La difficulté est de comprendre le type retourné par `embedAll` et comment le passer à `addAll`.

### Raison de l'utilisation de l'IA

Comprendre les types retournés par les méthodes de LangChain4j avant de continuer le test.

### Prompt utilisé

> Pourquoi embedAll ne retourne pas directement une liste d'embeddings ? Comment récupérer la liste pour utiliser addAll ?

### Réponse de l'IA

La méthode `embedAll` retourne un objet `Response<List<Embedding>>`. Pour récupérer la liste des embeddings, il faut utiliser la méthode `content()`.

```java
List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
embeddingStore.addAll(embeddings, segments);
```

Les deux listes doivent correspondre dans le même ordre, car chaque embedding représente un segment de texte.

### Ce que j'ai appris

La méthode `embedAll` renvoie un objet qui contient le résultat et pas directement la liste. Avec `content()`, je récupère les vecteurs que je peux ensuite associer aux segments d'origine dans le magasin.

## Utilisation 2 - Routage de la recherche Web

### Problème rencontré

Dans `TestAvecWeb`, le routeur par défaut utilise les deux retrievers. Même pour une question sur une actualité, il peut donc rechercher dans le PDF du cours.

### Raison de l'utilisation de l'IA

Comprendre comment limiter la recherche à la source adaptée à la question.

### Prompt utilisé

> Dans mon RAG avec Tavily et un PDF, pourquoi le modèle reçoit aussi des passages du PDF quand la question concerne seulement une actualité ? Comment éviter ça ?

### Réponse de l'IA

`DefaultQueryRouter` transmet la requête à tous les retrievers configurés. Pour sélectionner la source en fonction de la question, il est possible d'utiliser `LanguageModelQueryRouter` avec une description différente pour chaque retriever.

```java
Map<ContentRetriever, String> sources = new HashMap<>();
sources.put(pdfRetriever, "Support de cours sur le RAG et le fine-tuning");
sources.put(webRetriever, "Actualités et informations disponibles sur Internet");
QueryRouter router = new LanguageModelQueryRouter(model, sources);
```

Il faut ensuite passer ce routeur au `DefaultRetrievalAugmentor` et vérifier dans les logs les sources sélectionnées. Le modèle peut choisir plusieurs sources si la question le nécessite.

### Ce que j'ai appris

Le retriever et le routeur n'ont pas le même rôle.Le routeur décide où effectuer la recherche, tandis que le retriever récupère les passages.Le routeur, par défaut, ne sélectionne pas selon le sujet de la question.