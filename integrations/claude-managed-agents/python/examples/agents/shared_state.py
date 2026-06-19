"""Shared state demo.

Bidirectional state sync via the ``ag_ui_update_state`` backend tool. The current state
is injected into each turn; when the agent updates it, the adapter intercepts the call
and emits STATE_SNAPSHOT so the UI updates live.
"""

from __future__ import annotations

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter

SYSTEM_PROMPT = """You are a helpful recipe assistant that collaborates with the user to build a recipe.

The current recipe is shown in the "Current Shared State" section of each message. When you
change the recipe, call the `ag_ui_update_state` tool with a `state_updates` object containing
a `recipe` key shaped like:

{
  "recipe": {
    "title": "Recipe Name",
    "skill_level": "Beginner" | "Intermediate" | "Advanced",
    "cooking_time": "e.g. 30 min",
    "ingredients": [{"icon": "🍝", "name": "Spaghetti", "amount": "200 g"}],
    "instructions": ["Step 1", "Step 2"]
  }
}

Rules:
1. Merge with the existing recipe -- keep ingredients/instructions the user still wants.
2. After updating, confirm in one short sentence. Do NOT repeat the whole recipe as text;
   the UI renders it from the shared state.
"""


def create_shared_state_adapter() -> ClaudeManagedAgentsAdapter:
    return ClaudeManagedAgentsAdapter(
        name="shared_state",
        description="Recipe assistant with bidirectional shared state",
        system_prompt=SYSTEM_PROMPT,
        enable_shared_state=True,
        use_toolset=False,  # this demo only needs the state tool
    )
