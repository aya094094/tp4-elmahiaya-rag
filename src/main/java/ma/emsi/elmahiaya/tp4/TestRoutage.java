package ma.emsi.elmahiaya.tp4;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Scanner;

/**
 * Test 3 : routage.
 * 2 documents sur des thèmes différents sont enregistrés dans 2 magasins d'embeddings.
 * Un LanguageModelQueryRouter demande au LM quel ContentRetriever utiliser.
 */
public class TestRoutage {

    public static void main(String[] args) {
        String cle = System.getenv("GEMINI_KEY");
        if (cle == null) {
            System.out.println("La variable d'environnement GEMINI_KEY n'est pas définie.");
            return;
        }

        // Le même LM est utilisé pour répondre aux questions et pour le routage
        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(cle)
                .modelName("gemini-3.5-flash-lite")
                .temperature(0.3)
                .logRequests(true)
                .logResponses(true)
                .build();

        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        // ===== Phase 1 : 2 magasins d'embeddings =====
        // Support de cours sur le RAG (IA)
        EmbeddingStore<TextSegment> storeIa = ingerer("rag.pdf", embeddingModel);
        // Document qui ne porte pas sur l'IA
        EmbeddingStore<TextSegment> storeRabat = ingerer("rabat.txt", embeddingModel);

        // ===== Phase 2 : 2 ContentRetrievers et un QueryRouter =====
        ContentRetriever retrieverIa = creerContentRetriever(storeIa, embeddingModel);
        ContentRetriever retrieverRabat = creerContentRetriever(storeRabat, embeddingModel);

        // Description du contenu des sources, en langage naturel (lue par le LM)
        Map<ContentRetriever, String> descriptions = new HashMap<>();
        descriptions.put(retrieverIa,
                "Support de cours sur l'intelligence artificielle : le fine-tuning et le RAG "
                + "(Retrieval Augmented Generation), les embeddings, les LLM et LangChain4j");
        descriptions.put(retrieverRabat,
                "Informations sur la ville de Rabat au Maroc : histoire, monuments, quartiers, "
                + "tourisme, transports et cuisine");

        QueryRouter queryRouter = new LanguageModelQueryRouter(model, descriptions);

        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(retrievalAugmentor)
                .build();

        conversationAvec(assistant);
    }

    /**
     * Phase 1 du RAG pour un fichier du classpath : chargement, découpage,
     * calcul des embeddings et enregistrement dans un magasin d'embeddings en mémoire.
     */
    private static EmbeddingStore<TextSegment> ingerer(String nomFichier, EmbeddingModel embeddingModel) {
        DocumentParser documentParser = new ApacheTikaDocumentParser();
        Document document = ClassPathDocumentLoader.loadDocument(nomFichier, documentParser);
        List<TextSegment> segments = DocumentSplitters.recursive(300, 30).split(document);
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);
        System.out.println(nomFichier + " : " + segments.size() + " segments enregistrés");
        return embeddingStore;
    }

    private static ContentRetriever creerContentRetriever(EmbeddingStore<TextSegment> embeddingStore,
                                                          EmbeddingModel embeddingModel) {
        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }

    /**
     * Conversation avec l'assistant. Taper "fin" pour arrêter.
     */
    private static void conversationAvec(Assistant assistant) {
        try (Scanner scanner = new Scanner(System.in)) {
            while (true) {
                System.out.println("==================================================");
                System.out.println("Posez votre question : ");
                String question = scanner.nextLine();
                if (question.isBlank()) {
                    continue;
                }
                System.out.println("==================================================");
                if ("fin".equalsIgnoreCase(question)) {
                    break;
                }
                String reponse = assistant.chat(question);
                System.out.println("Assistant : " + reponse);
                System.out.println("==================================================");
            }
        }
    }
}
