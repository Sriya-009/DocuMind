"""Token-budgeted conversational context; history is context, never document evidence."""
from src.memory.conversation import get_context

def _estimate_tokens(text):
    try:
        import tiktoken
        enc=tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text or ""))
    except Exception:
        # Conservative fallback for mixed prose, identifiers and code.
        return max(1,(len(text or "")+2)//3)

def build_history(conversation_id,max_messages=10,max_tokens=None):
    messages=get_context(conversation_id)
    budget=max_tokens or 3000
    selected=[];used=0
    for message in reversed(messages[-max_messages:]):
        content=message.get("content","")
        cost=_estimate_tokens(content)+8
        if selected and used+cost>budget:break
        if not selected and cost>budget:
            # Retain the tail of the most recent message without splitting history roles.
            words=content.split()
            while words and _estimate_tokens(" ".join(words))+8>budget:words=words[1:]
            item=dict(message);item["content"]=" ".join(words)
            selected.append(item);break
        selected.append(message);used+=cost
    selected.reverse()
    return selected
