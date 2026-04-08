"""
LLM Interface Module
Interface with OpenAI's ChatGPT for answer generation
"""
from typing import List, Optional
import os
from openai import OpenAI
from dotenv import load_dotenv


class LLMInterface:
    """Interface with OpenAI's ChatGPT API."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        """
        Initialize the LLM interface.
        
        Args:
            api_key: OpenAI API key (if None, will look for OPENAI_API_KEY env var)
            model: Model name to use
        """
        load_dotenv()
        
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
    
    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[str],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate an answer based on a question and retrieved chunks.
        
        Args:
            question: User's question
            retrieved_chunks: List of relevant text chunks
            system_prompt: Optional custom system prompt
            
        Returns:
            Generated answer
        """
        if system_prompt is None:
            system_prompt = """You are a helpful assistant that answers questions based on provided context. 
Answer only based on the context given. If the answer is not in the context, say "I don't have information about this in the provided document."
Be concise and clear."""
        
        # Combine retrieved chunks into context
        context = "\n\n".join(retrieved_chunks)
        
        user_message = f"""Context from the document:
{context}

Question: {question}

Please answer the question based only on the context provided above."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            raise ValueError(f"Error generating answer: {str(e)}")


def answer_question(question: str, retrieved_chunks: List[str], api_key: Optional[str] = None) -> str:
    """
    Convenience function to generate an answer.
    
    Args:
        question: User's question
        retrieved_chunks: List of relevant text chunks
        api_key: OpenAI API key (optional)
        
    Returns:
        Generated answer
    """
    llm = LLMInterface(api_key=api_key)
    return llm.generate_answer(question, retrieved_chunks)
