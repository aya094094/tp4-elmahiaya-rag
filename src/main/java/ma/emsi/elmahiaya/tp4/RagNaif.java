package ma.emsi.elmahiaya.tp4;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.util.List;
import java.util.Scanner;

/**
 * Test 1 : RAG "naïf".
 * Les différentes étapes du RAG sont explicites (pas cachées comme dans le RAG facile).
 */
public class RagNaif {

    public static void main(String[] args) {
        String cle = System.getenv("GEMINI_KEY");
        if (cle == null) {
            System.out.println("La variable d'environnement GEMINI_KEY n'est pas définie.");
            return;
        }

        // Température basse pour le RAG.
        // Logging des requêtes et des réponses pour voir ce que le RAG ajoute à la question.
        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(cle)
                .modelName("gemini-3.5-flash-lite")
                .temperature(0.3)
                .logRequests(true)
                .logResponses(true)
                .build();

        // ===== Phase 1 du RAG : enregistrement des embeddings =====

        // Parseur de fichiers PDF (Apache Tika)
        DocumentParser documentParser = new ApacheTikaDocumentParser();
        // Le fichier PDF est dans src/main/resources, donc dans le classpath
        Document document = ClassPathDocumentLoader.loadDocument("rag.pdf", documentParser);

        // Découpage du document en morceaux (chunks) de 300 tokens max, avec 30 tokens de chevauchement
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
        List<TextSegment> segments = splitter.split(document);

        // Modèle d'embeddings
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        // embedAll retourne une Response<List<Embedding>> ; content() donne les embeddings
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();

        // Magasin d'embeddings en mémoire
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);
        System.out.println("Nombre de segments enregistrés : " + segments.size());

        // ===== Phase 2 du RAG : utilisation des embeddings pour répondre aux questions =====

        // Récupère les 2 segments les plus pertinents, seulement si leur score est >= 0.5
        ContentRetriever contentRetriever = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        // Mémoire pour 10 messages
        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);

        // Création de l'assistant, avec le ContentRetriever
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .contentRetriever(contentRetriever)
                .build();

        // Première question sur le contenu du fichier PDF
        String question = "Quelle est la signification de 'RAG' ; à quoi ça sert ?";
        String reponse = assistant.chat(question);
        System.out.println("Question : " + question);
        System.out.println("Assistant : " + reponse);

        // Plusieurs questions sans avoir à recompiler
        conversationAvec(assistant);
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
