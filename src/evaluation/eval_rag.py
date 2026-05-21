def evaluate_answer_quality(generated_answer: str, reference_answer: str) -> dict:
    """
    Evaluate a RAG-generated answer against a ground truth answer.
    
    Args:
        generated_answer: The answer output by the system.
        reference_answer: The correct/expected answer.
        
    Returns:
        Dictionary with metrics (ROUGE-L, BERTScore, etc.).
    """
    # TODO: Compute ROUGE score
    # TODO: Compute BERTScore (if model available)
    return {
        "rouge_l": 0.0,
        "bert_score": 0.0
    }

def evaluate_retrieval(retrieved_docs: list, relevant_doc_ids: list) -> dict:
    """
    Evaluate the quality of the retrieval step.
    
    Args:
        retrieved_docs: List of documents returned by the retriever.
        relevant_doc_ids: List of IDs that were expected.
        
    Returns:
        Dictionary with metrics like Recall@K, Precision@K.
    """
    # TODO: Compute Recall@K
    return {
        "recall_at_k": 0.0
    }

