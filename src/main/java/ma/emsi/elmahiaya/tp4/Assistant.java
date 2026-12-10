package ma.emsi.elmahiaya.tp4;

/**
 * Assistant conversationnel utilisé par les différents tests.
 * AiServices crée une instance (un proxy) qui implémente cette interface.
 */
public interface Assistant {
    // Prend un message de l'utilisateur et retourne la réponse du LLM.
    String chat(String userMessage);
}
