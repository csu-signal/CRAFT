import copy
from enum import Enum
import json
import random
import re
import os
from typing import Dict, List, Optional, Any, Tuple
from openai import OpenAI, BadRequestError
from datetime import datetime
from task_progress_tracker import TaskProgressTracker
from structure_generator_v2 import (
    generate_dataset,
    get_director_views as get_director_views_fn,
    validate_placement_action,
    apply_placement_action,
    ALL_COORDS, OPTIONAL, REQUIRED_FULL,
       get_block_encoding_reference,       
    get_coordinate_system_reference     
)
# from oracle import enumerate_correct_actions
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
 
from agents.builder_tools import simulate_move

class BuilderType(Enum):
    Base = "Base"
    Literal1 = "Literal1"
    Pragmatic1 = "Pragmatic1"
    Literal2 = "Literal2"
    Pragmatic2 = "Pragmatic2"
    Literal3 = "Literal3"
    Pragmatic3 = "Pragmatic3"

pragmatic_addIns = {
    BuilderType.Base: '',
    BuilderType.Literal1: """
Read each director's message at face value.
Use only the semantic meaning of the directors' utterances and your prior beliefs in your interpretation. 
Disregard director intent or informativeness and consider only the literal interpretation.
""",
    BuilderType.Pragmatic1: '''
Infer what you can from the director's message.

Before deciding on a move, consider the following and make inferences based on your own thinking:
1. Identify which director gave the most informative description in order to take an action and further the task.
2. Do you think any of the dialogue is false or misleading?
3. Do you find the dialogue to be appropriate and focused on the task?
4. Do you find the meaning of any words used in the dialogue to be unclear or obscure?
''',
    BuilderType.Literal2: """
Interpret each director's messages with strict literalism.
Use only the semantic meaning of the directors' utterances and your prior beliefs in your interpretation. 
Treat the director statements as a series of literal propositions, independent of the speaker's goals.
""",
    BuilderType.Pragmatic2: '''
Infer what you can from the director's message.

Before deciding on a move, consider the following and make inferences based on your own thinking:
1. Do you find any of the dialogue to be unnecessary in order for you to understand the perspectives of the directors?
2. Do find that any of the observations or conclusions made in the dialogue lack adequate evidence to support their ideas? 
3. Do you find the dialogue to be appropriate and focused on the task?
4. Do you find the organization of the dialogue to be clear and easy to follow?
''',
    BuilderType.Literal3: """
Restrict interpretation to the compositional semantics of each utterance.
Disregard pragmatic inference or speaker intent; evaluate statements solely as independent logical propositions.
Base interpretations exclusively on literal meaning and established prior knowledge.
""",
    BuilderType.Pragmatic3: '''
Infer what you can from the director's message.

Before deciding on a move, consider the following and make inferences based on context, intent, and shared knowledge
1. Do you find the dialogue to be informative enough to take an action and further the task?
2. Is any of this phrasing potentially misrepresentative?
3. Does the exchange remain focused, or does it drift into irrelevant details?
4. Is the structure of this conversation easy to navigate?
''',
}

# ── Builder model providers ───────────────────────────────────
# All three go through the OpenAI SDK, so the prompt, tool-calling and parsing
# code below is unchanged:
#   openai    -- gpt-* etc. (default)
#   anthropic -- claude-*, via Anthropic's OpenAI-compatible endpoint
#                (needs CLAUDE_API_KEY or ANTHROPIC_API_KEY)
#   ollama    -- local models such as qwen2.5:7b-instruct, via Ollama's
#                OpenAI-compatible endpoint (OLLAMA_BASE_URL to override)
ANTHROPIC_OPENAI_BASE_URL = "https://api.anthropic.com/v1/"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL_PREFIXES = ("qwen", "llama", "mistral", "gemma", "deepseek", "phi")


# ── Parse-failure retries ─────────────────────────────────────
# Same rules as the rollout harness (run_multiTurn_builder_local.py): the move
# line is pulled out of the reply wherever it is, and a reply that still can't
# be parsed is re-prompted for the format up to `max_parse_retries` times before
# it is treated as a CLARIFY. A real CLARIFY from the model is a valid answer
# and is never retried.
MOVE_PREFIXES = ("PLACE:", "REMOVE:", "CLARIFY:")
# Clarifications produced by this code, not by the model.
NON_MODEL_CLARIFY_PREFIXES = (
    "Could not parse response", "Parse error", "Error in move generation",
    "No response from API", "Builder produced no final text", "Builder loop did not execute",
)
# Added to the Builder's system prompt, word for word as in the rollout harness.
ONE_LINE_INSTRUCTION = (
    " Output EXACTLY ONE line and nothing else: no preamble, no markdown, "
    "no code fences, no explanation after the line."
)
# For the tool-use path the model must still be free to call simulate_move, so
# only its FINAL answer is held to one line.
ONE_LINE_INSTRUCTION_TOOLS = (
    " Your final answer must be EXACTLY ONE line and nothing else: no preamble, "
    "no markdown, no code fences, no explanation after the line."
)
# Output cap for the plain Builder call and for retries, by provider; matches
# the rollout harness (400 for local/OpenAI-style models, 4096 for Claude, whose
# adaptive thinking shares the budget). The old full-game value was 250.
DEFAULT_BUILDER_MAX_TOKENS = {"anthropic": 4096, "ollama": 400, "openai": 400}

FORMAT_REMINDER = (
    "That was not in the required format. Reply with ONE line only, "
    "starting with PLACE:, REMOVE: or CLARIFY:, using exactly:\n"
    "PLACE:block_code:position:layer:CONFIRM:interpretation\n"
    "PLACE:block_code:position:layer:span_to:CONFIRM:interpretation\n"
    "REMOVE:position:layer:CONFIRM:interpretation\n"
    "REMOVE:position:layer:span_to:CONFIRM:interpretation\n"
    "CLARIFY:your question\n"
    "No other text."
)


def extract_move_line(text):
    """The PLACE/REMOVE/CLARIFY line from a reply, wherever it appears
    (skips preambles, markdown, bullets and code fences). None if there is none."""
    if not text:
        return None
    cleaned = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "")
    for raw_line in cleaned.splitlines():
        line = raw_line.strip().strip("[]").strip()
        line = re.sub(r"^\*\*(.*?)\*\*$", r"\1", line).strip()
        line = re.sub(r"^(?:[-*>]\s+|\d+[.)]\s+)", "", line)
        line = line.strip("*").strip()
        upper = line.upper()
        for prefix in MOVE_PREFIXES:
            if upper.startswith(prefix):
                return prefix + line[len(prefix):]
    match = re.search(r"\b(PLACE|REMOVE|CLARIFY):", cleaned, flags=re.IGNORECASE)
    if match:
        tail = cleaned[match.start():].splitlines()[0].strip().strip("[]").strip().rstrip("*")
        return match.group(1).upper() + tail[len(match.group(1)):]
    return None


def reject_reason(raw, move, reasoning_chars=0) -> str:
    """Why a reply was rejected: thinking_only | empty | no_move_line | parse_error | other."""
    text = str((move or {}).get("clarification", ""))
    if not raw and reasoning_chars:
        return "thinking_only"     # a thinking model put everything in its reasoning, no answer text
    if not raw or text.startswith(("No response from API", "Builder produced no final text",
                                   "Builder loop did not execute")):
        return "empty"
    if text.startswith("Could not parse response"):
        return "no_move_line"
    if text.startswith("Parse error"):
        return "parse_error"
    return "other"


def is_parse_failure(move) -> bool:
    """True for a CLARIFY this code produced because the reply couldn't be used."""
    if not isinstance(move, dict) or move.get("action") != "clarify":
        return False
    return str(move.get("clarification", "")).startswith(NON_MODEL_CLARIFY_PREFIXES)


# ── Configuration errors ───────────────────────────────────────
# A wrong model name, a bad API key or a missing endpoint will fail on every
# call, so these are re-raised instead of being turned into a CLARIFY: a
# misconfigured run stops at once rather than playing every turn without a Builder.
_CONFIG_ERROR_TYPES = ("NotFoundError", "AuthenticationError", "PermissionDeniedError")
_CONFIG_ERROR_TEXT = ("model_not_found", "not_found_error", "does not exist", "invalid x-api-key",
                      "invalid api key", "incorrect api key", "authentication_error",
                      "could not resolve authentication method")


def is_config_error(exc) -> bool:
    """True for model-not-found / authentication / permission / 404 errors."""
    if type(exc).__name__ in _CONFIG_ERROR_TYPES:
        return True
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403, 404):
        return True
    text = str(exc).lower()
    return any(t in text for t in _CONFIG_ERROR_TEXT)


def builder_provider(model_name: str) -> str:
    """Which API serves this Builder model. Set BUILDER_PROVIDER to override."""
    forced = os.environ.get("BUILDER_PROVIDER")
    if forced:
        return forced
    m = (model_name or "").lower()
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith(OLLAMA_MODEL_PREFIXES) or ":" in m:
        return "ollama"
    return "openai"


# BuilderAgent has prompt_addin, and its move calls use it.
SUPPORTS_PROMPT_ADDIN = True

class BuilderAgent:
    """Builder agent that uses API calls (OpenAI, Anthropic or Ollama)"""
    
    def __init__(self, api_key=None, model_name="gpt-4o-mini", oracle_moves=None, prompt_addin=BuilderType.Base,
                 client=None):
        self.model_name = model_name
        self.oracle_moves = oracle_moves
        # The pragmatic/literal prompt add-in (BuilderType) used whenever a prompt
        # function isn't given one explicitly. Set it once, e.g.
        # builder_agent.prompt_addin = BuilderType.Pragmatic1. Previously the move
        # calls never passed an add-in, so the Builder always got BuilderType.Base.
        self.prompt_addin = prompt_addin
        # client: a ready chat client (e.g. local_builder_client.LocalChatClient for a model
        # loaded from disk). It is used as is, whatever the model name says.
        self.provider = "local" if client is not None else builder_provider(model_name)
        self._drop_temperature = False
        # Parse-failure retries (run_craft.py sets this from --builder_parse_retries).
        self.max_parse_retries = 2
        # Output cap for the plain call and for retries (run_craft.py: --builder_max_tokens).
        self.max_output_tokens = DEFAULT_BUILDER_MAX_TOKENS.get(self.provider, 400)
        # "Output EXACTLY ONE line" in the system prompt (run_craft.py:
        # --builder_no_one_line_instruction turns it off, for the old prompt).
        self.one_line_instruction = True
        self.last_attempts = 0          # model replies used for the last move (1 + retries)
        self.last_raw_text = ""         # the last reply received
        self.last_parse_failed = False  # still unparseable after all retries
        self.last_rejected = []         # every rejected reply this move, with why
        # Optional text appended to the END of the Builder prompt (run_craft.py
        # sets it per turn, e.g. the policy recommendation with --no_policy_filter;
        # None = prompt unchanged). Same position as the rollout harness's note.
        self.prompt_note = None
        if client is not None:
            self.client = client
        elif self.provider == "anthropic":
            # api_key from run_craft.py is the OpenAI key, so it is not used here.
            # Directors read CLAUDE_API_KEY; accept either name.
            key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")
            if not key:
                raise ValueError(f"Builder '{model_name}' needs CLAUDE_API_KEY or ANTHROPIC_API_KEY (e.g. in .env).")
            self.client = OpenAI(api_key=key, base_url=ANTHROPIC_OPENAI_BASE_URL)
        elif self.provider == "ollama":
            self.client = OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)
        else:
            self.client = OpenAI(api_key=api_key) if api_key else OpenAI()
        print(f"[builder] {model_name} via {self.provider}")
        # Thinking control for Ollama models (run_craft.py --builder_reasoning_effort, or the
        # BUILDER_REASONING_EFFORT environment variable): sent as reasoning_effort, which
        # Ollama's OpenAI-compatible endpoint honours ("none" = no thinking). None = not sent.
        self.reasoning_effort = os.environ.get("BUILDER_REASONING_EFFORT") or None
        self.last_reasoning_chars = 0   # length of the last reply's separate reasoning text
        # OpenAI reasoning models (GPT-5 family, o-series) reject max_tokens and want
        # max_completion_tokens; switched on the first time the API says so (logged).
        self._use_max_completion = False

    def _create(self, **kwargs):
        """
        chat.completions.create with provider quirks handled:
          * Claude requires max_tokens; calls that don't set one get 1024.
          * Newer Claude models reject a non-default temperature. On that
            error, temperature is dropped for the rest of the run (logged).
        """
        if self.provider == "anthropic":
            kwargs.setdefault("max_tokens", 1024)
        if self._drop_temperature:
            kwargs.pop("temperature", None)
        if self.reasoning_effort and self.provider in ("ollama", "openai"):
            # Ollama: thinking on/off. OpenAI reasoning models (GPT-5 family): reasoning effort.
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}),
                                    "reasoning_effort": self.reasoning_effort}
        if self._use_max_completion and "max_tokens" in kwargs:
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
        for _ in range(3):   # at most: drop temperature, switch the token-limit name, succeed
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except BadRequestError as e:
                msg = str(e).lower()
                if "max_tokens" in kwargs and "max_completion_tokens" in msg:
                    self._use_max_completion = True
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    print(f"[builder] {self.model_name} wants max_completion_tokens instead of max_tokens; "
                          f"switching for the rest of the run (it also counts reasoning tokens)")
                    continue
                if "temperature" in kwargs and "temperature" in msg:
                    self._drop_temperature = True
                    print(f"[builder] {self.model_name} rejected temperature; "
                          f"using the model default from now on ({str(e)[:120]})")
                    kwargs.pop("temperature")
                    continue
                raise
        else:
            raise RuntimeError(f"[builder] {self.model_name}: request still rejected after adjusting "
                               f"temperature / token-limit parameters")
        self.last_reasoning_chars = self._reasoning_chars(resp)
        return resp

    @staticmethod
    def _reasoning_chars(resp):
        """Length of the separate reasoning text a thinking model returned (Ollama: 'reasoning')."""
        try:
            msg = resp.choices[0].message
        except Exception:  # noqa: BLE001
            return 0
        extra = getattr(msg, "model_extra", None) or {}
        text = (getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
                or extra.get("reasoning") or extra.get("reasoning_content") or "")
        return len(text) if isinstance(text, str) else 0

    def format_oracle_moves_for_prompt(self, moves):
        """
        Format correct moves for builder prompt.
        Large blocks include span_to, small blocks do not.
        """
        lines = []
        for m in moves:
            action = m["action"]
            block  = m.get("block", "")
            pos    = m["position"]
            layer  = m["layer"]
            span   = m.get("span_to")
            
            if action == "place":
                if span:
                    lines.append(f"  PLACE {block} at {pos} layer {layer} spanning to {span}")
                else:
                    lines.append(f"  PLACE {block} at {pos} layer {layer}")
            elif action == "remove":
                if span:
                    lines.append(f"  REMOVE from {pos} layer {layer} spanning to {span}")
                else:
                    lines.append(f"  REMOVE from {pos} layer {layer}")
        
        return "\n".join(lines)

    def compute_builder_prompt_section_lengths(self, prompt: str, tokenizer=None) -> dict:
        """
        Breaks down token length of each major section of the builder prompt.
        """
        import re
        model_name_dummy = "Qwen/Qwen2.5-7B-Instruct"
        tokenizer_dummy = AutoTokenizer.from_pretrained(model_name_dummy)

        def tok(text):
            if tokenizer_dummy:
                return len(tokenizer_dummy.encode(text, add_special_tokens=False))
            return len(text.split())  # fallback: word count

        sections = {}
        sections["total_prompt_tokens"] = tok(prompt)

        def extract(pattern):
            m = re.search(pattern, prompt, re.DOTALL)
            return tok(m.group(0)) if m else 0

        sections["spatial_orientation"]     = extract(r"SPATIAL ORIENTATION.*?DIRECTOR PERSPECTIVE GUIDE")
        sections["director_perspective"]    = extract(r"DIRECTOR PERSPECTIVE GUIDE.*?EXAMPLE FRAME OF REFERENCE")
        sections["frame_of_reference_ex"]   = extract(r"EXAMPLE FRAME OF REFERENCE.*?CURRENT BOARD STATE")
        sections["current_board_state"]     = extract(r"CURRENT BOARD STATE.*?AVAILABLE BLOCKS")
        sections["available_blocks"]        = extract(r"AVAILABLE BLOCKS.*?(?:CANDIDATE MOVES|DIRECTOR DISCUSSION)")
        sections["oracle_section"]          = extract(r"CANDIDATE MOVES.*?DIRECTOR DISCUSSION") if "CANDIDATE MOVES" in prompt else 0
        sections["director_discussion"]     = extract(r"DIRECTOR DISCUSSION.*?DECISION RULE")
        sections["decision_rule"]           = extract(r"DECISION RULE.*?STACKING RULES")
        sections["stacking_rules"]          = extract(r"STACKING RULES.*?FRAME OF REFERENCE RULE")
        sections["frame_of_reference_rule"] = extract(r"FRAME OF REFERENCE RULE.*?LARGE BLOCK RULE")
        sections["large_block_rule"]        = extract(r"LARGE BLOCK RULE.*?EXAMPLE SPAN ANALYSIS")
        sections["span_example"]            = extract(r"EXAMPLE SPAN ANALYSIS.*?WHEN MOVES FAIL")
        sections["when_moves_fail"]         = extract(r"WHEN MOVES FAIL.*?OUTPUT FORMAT")
        sections["output_format"]           = extract(r"OUTPUT FORMAT.*?$")

        print(f"\n{'='*55}")
        print(f"  BUILDER PROMPT TOKEN BREAKDOWN")
        print(f"{'='*55}")
        for k, v in sections.items():
            if k != "total_prompt_tokens":
                bar = "█" * (v // 20)
                print(f"  {k:<30} {v:>5} {'tokens' if tokenizer else 'words'}  {bar}")
        print(f"  {'─'*50}")
        print(f"  {'total':<30} {sections['total_prompt_tokens']:>5} {'tokens' if tokenizer else 'words'}")
        print(f"{'='*55}\n")

        return sections

    def create_builder_prompt(self, director_discussion, current_state, 
                          available_blocks, oracle_moves=None, builderPromptAddin = None):  
        """Create builder prompt with confirmation system"""
        if builderPromptAddin is None:   # not given: use the agent's add-in
            builderPromptAddin = getattr(self, "prompt_addin", None) or BuilderType.Base
        

        block_reference = get_block_encoding_reference()
        coordinate_reference = get_coordinate_system_reference()
        print(pragmatic_addIns[builderPromptAddin])
        print(f"  [PROMPT] oracle_moves received: {oracle_moves is not None}, count={len(oracle_moves) if oracle_moves else 0}")

        oracle_section = ""
        if oracle_moves:
            formatted = self.format_oracle_moves_for_prompt(oracle_moves)

            # oracle_section = f"""
            # CANDIDATE MOVES (verified physically valid for this turn):
            # {formatted}

            # Select the candidate that best matches the directors' descriptions.
            # In your CONFIRM field, write 2-3 sentences covering:
            # 1. Which director(s) you are following and why their instruction matches this candidate.
            # 2. What the other director(s) said and whether they agreed, conflicted, or addressed a different part of the structure.
            # 3. Why you chose this candidate over any others in the list.
            # """

            oracle_section = f"""
            CANDIDATE MOVES (verified physically valid for this turn):
            {formatted}

            From this list, select the move that you believe at least one director is asking for based on their discussion.
            If no candidate clearly matches what any director is describing, CLARIFY.
            """
           
         

        
        return f"""You are a Builder in a collaborative LEGO construction task.

The three Directors (D1, D2, and D3) have to instruct you to build a single structure that is consistent with the private views of the structure they have.
Your job is to place, move, or remove blocks on the board to build the structure.
From a top-down view of the target structure, D1's private view is of the left wall of the structure, D2's view is of the top wall of the structure, and D3's view of the right wall of the structure.
From where the builder sits, D1 is to their left, D2 is across from them, and D3 is to their right.

{pragmatic_addIns[builderPromptAddin]}

SPATIAL ORIENTATION (use only in your thinking)
The coordinate grid from above:
  (0,0) (0,1) (0,2)   ← this is the "far" / "back" row
  (1,0) (1,1) (1,2)
  (2,0) (2,1) (2,2)   ← this is the "near" / "front" row
Large blocks span SIDEWAYS or FORWARD/BACK — never stacked vertically.

DIRECTOR PERSPECTIVE GUIDE:
D1: From left to right, sees cells (0,0), (1,0), (2,0) across all layers.
D2: From left to right, sees cells (0,0), (0,1), (0,2) across all layers.
D3: From left to right, sees cells (0,2), (1,2), (2,2) across all layers.

When interpreting the instructions from D1, D2, or D3 instructions, you MUST adopt the frame of reference of the speaker. 
For instance, to D1, "my bottom left corner" is coordinate (0,0) at layer 0 and "my top right corner" is coordinate (2,0) at layer 2. 
To D2, "my bottom left corner" is coordinate (0,0) at layer 0 and "my top right corner" is coordinate (0,2) at layer 2. 
To D3, "my bottom left corner" is coordinate (0,2) at layer 0 and "my top right corner" is coordinate (2,2) at layer 2.

EXAMPLE FRAME OF REFERENCE ANALYSIS:
    Given board state
    {{
        "(0,0)": [],
        "(0,1)": [],
        "(0,2)": [],
        "(1,0)": [],
        "(1,1)": [],
        "(1,2)": [],
        "(2,0)": [],
        "(2,1)": [],
        "(2,2)": []
    }}
    Given utterance
    [D1: Could you please place a small orange block in my bottom left corner?]
    Correct move
    [PLACE:os:(0,0):0:CONFIRM:Placing small orange block at bottom-left of D1's side as requested".]
    Given utterance
    [D2: Please remove the large orange block from my bottom left and middle cells.]
    Correct move
    [REMOVE:(0,0):0:(0,1):CONFIRM:Removing the large orange block from bottom-left+bottom-middle of D2's side as requested.]
    Given utterance
    [D3: Let's begin by placing a large green block across the left and middle cells of my bottom layer.]
    Correct move
    [PLACE:gl:(0,2):0:(1,2):CONFIRM:Placing large green block across the left and middle cells of D3's bottom layer as requested.]

Positions invisible to ALL directors: (1,1) and (2,1)
A large block that is visible to ANY of the directors CANNOT span EITHER (1,1) or (2,1)
— only inferred from what's missing in other views
    CURRENT BOARD STATE: {json.dumps(current_state, indent=2)}
    AVAILABLE BLOCKS: {', '.join(available_blocks)}

    {block_reference} 
    {coordinate_reference}
{oracle_section}
DIRECTOR DISCUSSION:
{director_discussion}
DECISION RULE: If 2+ directors agree on a block or position, do that first.
If all three disagree, pick the most specific instruction.
STACKING RULES:
- "layer" means stack depth, NOT grid row
- ALWAYS calculate layer from CURRENT BOARD STATE, never trust director-specified layers
- Before ANY place: count blocks at target position from CURRENT BOARD STATE
  → You MUST place new blocks one layer above the number of blocks at that position (e.g., if position (0,1) has ['gs', 'ol'] → next block goes at layer 2; if position (0,1) has [''] → next block goes at layer 0
- Before ANY remove: verify position is non-empty in CURRENT BOARD STATE
  → If empty, do NOT attempt removal — tell directors and suggest placing instead
  
FRAME OF REFERENCE RULE:
IMPORTANT: When choosing where to place a block, you MUST adopt the frame of reference of the director whose instruction you are following.
REMINDER: "The left" of D1's view is coordinate (0,0) and "the right" is coordinate (2,0). 
"The left" of D2's view is coordinate (0,0) and "the right" is coordinate (0,2). 
"The left" of D3's view is coordinate (0,2) and "the right" is coordinate (2,2).
NEVER deviate from these frames of reference when executing instructions.

LARGE BLOCK RULE:
Large blocks span TWO adjacent cells — you MUST specify both endpoints.

To choose span_to:
- Identify the TWO director-relative cells explicitly referenced (e.g., "left+middle", "middle+right", "bottom left+bottom middle").
- Convert those two cells into global coordinates using the DIRECTOR PERSPECTIVE GUIDE.
- Ensure BOTH cells lie on the correct wall for that director.
- Set position to one endpoint and span_to to the other endpoint.
- Before outputting, verify:
  (a) position and span_to are orthogonal neighbors,
  (b) both endpoint stacks have the SAME height (so placement/removal is on the same layer),
  (c) neither endpoint is an invisible cell ((1,1) or (2,1)).

NEVER place OR remove a large block if span_to is None — it will always fail.

Format: PLACE:block:position:layer:span_to:CONFIRM:reason
Example: PLACE:gl:(0,0):0:(1,0):CONFIRM:Placing large green block across the left and middle cells of D1's bottom layer as requested

If a director says "green large in the corner", you must figure out 
which two adjacent cells it spans from the CURRENT BOARD STATE.
NEVER place OR remove a large block if span_to is None — it will always fail.
If you try to remove a large block, you MUST check the board state to see where spans contain the same block.

EXAMPLE SPAN ANALYSIS:
    Given board state
    {{
        "(0,0)": [],
        "(0,1)": [],
        "(0,2)": [],
        "(1,0)": [],
        "(1,1)": [],
        "(1,2)": [],
        "(2,0)": [],
        "(2,1)": [
            "gl"
        ],
        "(2,2)": [
            "gl"
        ]
    }}
    Given raw move
    [REMOVE:(2,2):0:CONFIRM:Removing the large green block from the bottom layer as requested by D3.]
    Correct move
    [REMOVE:(2,2):0:(2,1):CONFIRM:Removing the large green block from the bottom layer as requested by D3.]

WHEN MOVES FAIL:
- Explain WHY: e.g., "I can't remove any block from the middle cell on the bottom layer. There is no block there. Suggest placing [block] instead."
- Never silently retry the same failed move

BEFORE PLACING: Think step by step to make sure that you have interpreted the instructions, including block color and size, and the director's frame of reference, correctly.

    Do not place a block at the same place where you have previously removed a block of the same color.

    Count blocks at target position from CURRENT BOARD STATE
    
    EXAMPLE BLOCK COUNT AT TARGET POSITION:
        Given board state:
        {{
            "(0,0)": [
              "os"
            ],
            "(0,1)": [],
            "(0,2)": [],
            "(1,0)": [],
            "(1,1)": [],
            "(1,2)": [
              "bl"
            ],
            "(2,0)": [
              "gl",
              "bl"
            ],
            "(2,1)": [
              "gl",
              "bl"
            ],
            "(2,2)": [
              "bl"
            ]
        }}
        Given raw move
        [PLACE:gl:(2,2):0:(2,1):CONFIRM:Placing large green block across the left and middle cells of D3's bottom layer as requested.]
        Correct move
        [PLACE:gl:(2,2):2:(2,1):CONFIRM:Placing large green block across the left and middle cells of D3's bottom layer as requested.]

    OUTPUT FORMAT - Choose ONE of these exact formats:

    1. To place small block: PLACE:block_code:position:layer:CONFIRM:interpretation
    Example: PLACE:bs:(0,0):0:CONFIRM:Placing blue small block at bottom-left of D1's side as requested

    2. To place large block: PLACE:block_code:position:layer:span_to:CONFIRM:interpretation
    Example: PLACE:gl:(0,0):0:(1,0):CONFIRM:Placing large green block across left and middle cells of D1's bottom layer

    3. To remove small block: REMOVE:position:layer:CONFIRM:interpretation
    Example: REMOVE:(1,2):0:CONFIRM:Removing the block from middle-right of D3's side as requested

    4. To remove large block: REMOVE:position:layer:span_to:CONFIRM:interpretation
    Example: REMOVE:(2,2):0:(2,1):CONFIRM:Removing large green block from D3's bottom layer as requested
    NOTE: REMOVE never includes block code — do NOT write REMOVE:bl:(0,0):...

    5. To clarify: CLARIFY:your specific question
    Example: CLARIFY:Which blue block should I move - the one on top or bottom?
    Always include CONFIRM section to show what you understood from their instructions."""


    def create_builder_prompt_with_tools(self, director_discussion, current_state,
                                     available_blocks, max_simulations=3,
                                     oracle_moves=None, builderPromptAddin = None):  
        """
        Thin wrapper: keep the base prompt exactly as-is, and append only tool policy.
        (No restatement of schemas / long contracts.)
        """
        base = self.create_builder_prompt(
        director_discussion=director_discussion,
        current_state=current_state,
        available_blocks=available_blocks,
        oracle_moves=oracle_moves,
        builderPromptAddin = builderPromptAddin)

        thin_addendum = f"""
---

TOOL MODE — simulate_move available ({max_simulations} calls max):

WORKFLOW:
1. Simulate each director's instruction once directly and literally.
2. Pick the result with greatest value for "progress".
3. Submit that exact move as your FINAL answer. DO NOT INVENT NEW MOVE AFTER SIMULATING.
4. If a sim fails (ok=False) → fix ONLY the field the hint specifies, retry once.
5. NEVER submit a move that returned ok=False.
6. NEVER submit a remove move where simulate shows structurePlacement=False — 
   even if it's the only ok=True simulation. In that case, CLARIFY instead.
7. NEVER clarify just because directors disagree — simulate and pick the best.
8. NEVER remove a block where simulate shows structurePlacement=False for that remove.
"""

        return base + thin_addendum



    def parse_builder_response(self, response_text):
        """Parse builder response including confirmation"""
        try:
            # response_text = response_text.strip()
            response_text = response_text.strip().strip("[]")  # add this

            # ── PLACE ─────────────────────────────────────────────
            if response_text.startswith("PLACE:"):
                parts = response_text.split(":", 6)

                # Large block: PLACE:block:position:layer:span_to:CONFIRM:interpretation
                if len(parts) == 7 and parts[5] == "CONFIRM":
                    return {
                        "action"      : "place",
                        "block"       : parts[1],
                        "position"    : parts[2],
                        "layer"       : int(parts[3]),
                        "span_to"     : parts[4],
                        "confirmation": parts[6]
                    }

                # Small block: PLACE:block:position:layer:CONFIRM:interpretation
                elif len(parts) >= 6 and parts[4] == "CONFIRM":
                    return {
                        "action"      : "place",
                        "block"       : parts[1],
                        "position"    : parts[2],
                        "layer"       : int(parts[3]),
                        "span_to"     : None,
                        "confirmation": parts[5]
                    }

                # Fallback: PLACE:block:position:layer
                elif len(parts) >= 4:
                    return {
                        "action"      : "place",
                        "block"       : parts[1],
                        "position"    : parts[2],
                        "layer"       : int(parts[3]),
                        "span_to"     : None,
                        "confirmation": f"Placing {parts[1]} at {parts[2]}"
                    }

            # ── REMOVE ────────────────────────────────────────────
            elif response_text.startswith("REMOVE:"):
                parts6 = response_text.split(":", 5)
                parts5 = response_text.split(":", 4)

                # Detect if second field is a block code (e.g. 'bl', 'os') vs a position '(x,y)'
                def is_position(s):
                    return s.strip().startswith("(")

                def is_block_code(s):
                    return len(s.strip()) <= 3 and not s.strip().startswith("(")

                # Strip optional block code if present: REMOVE:bl:(0,0):0:span_to:CONFIRM:reason
                raw_parts = response_text.split(":")
                if len(raw_parts) >= 2 and is_block_code(raw_parts[1]):
                    # Rebuild without the block code
                    response_text = "REMOVE:" + ":".join(raw_parts[2:])
                    parts6 = response_text.split(":", 5)

                # Large block: REMOVE:position:layer:span_to:CONFIRM:reason
                if len(parts6) == 6 and parts6[4] == "CONFIRM":
                    return {
                        "action": "remove",
                        "position": parts6[1],
                        "layer": int(parts6[2]),
                        "span_to": parts6[3],
                        "confirmation": parts6[5]
                    }
                # Small block: REMOVE:position:layer:CONFIRM:reason
                parts5 = response_text.split(":", 4)
                if len(parts5) >= 5 and parts5[3] == "CONFIRM":
                    return {
                        "action": "remove",
                        "position": parts5[1],
                        "layer": int(parts5[2]),
                        "span_to": None,
                        "confirmation": parts5[4]
                    }
            # ── CLARIFY ───────────────────────────────────────────
            elif response_text.startswith("CLARIFY:"):
                return {
                    "action"       : "clarify",
                    "clarification": response_text[8:]
                }

            # ── Fallback ──────────────────────────────────────────
            return {
                "action"       : "clarify",
                "clarification": f"Could not parse response: {response_text}"
            }

        except Exception as e:
            return {
                "action"       : "clarify",
                "clarification": f"Parse error: {str(e)}"
            }
            

    def _with_note(self, prompt):
        note = getattr(self, "prompt_note", None)
        return f"{prompt}\n\n{note}" if note else prompt

    def get_builder_prompt(self, director_discussion, current_state, available_blocks,
                       use_tools=False, max_simulations=3, oracle_moves=None, builderPromptAddin = None):  # ← add
        if use_tools:
                return self._with_note(self.create_builder_prompt_with_tools(
                    director_discussion, current_state, available_blocks,
                    max_simulations=max_simulations,
                    oracle_moves=oracle_moves, 
                    builderPromptAddin = builderPromptAddin 
                ))
        return self._with_note(self.create_builder_prompt(
                director_discussion, current_state, available_blocks,
                oracle_moves=oracle_moves, builderPromptAddin = builderPromptAddin  
            ))

    def _parse_reply(self, raw):
        """Move from a full model reply (the move line is extracted first)."""
        if not raw:
            return {"action": "clarify", "clarification": "No response from API"}
        line = extract_move_line(raw)
        if line is None:
            return {"action": "clarify", "clarification": f"Could not parse response: {raw[:200]}"}
        return self.parse_builder_response(line)

    def _record_rejection(self, attempt, raw, move, finish_reason):
        rec = {
            "attempt": attempt,
            "reason": reject_reason(raw, move, self.last_reasoning_chars),
            # Characters of separate reasoning text (thinking models); >0 with empty text
            # means the thinking used the whole output budget.
            "reasoning_chars": self.last_reasoning_chars,
            # True when the reply stopped at the output cap: a reply cut off
            # before its move line has nothing to parse.
            "hit_output_cap": finish_reason in ("length", "max_tokens"),
            "finish_reason": finish_reason,
            "text": raw,
        }
        self.last_rejected.append(rec)
        return rec

    def _retry_unparsed(self, messages, raw, move, finish_reason=None, **create_kwargs):
        """
        Re-prompt for the format while `move` is a parse failure, up to
        max_parse_retries times. `messages` is the conversation that produced
        `raw`, WITHOUT that reply; each retry appends the reply and the format
        reminder, so the model sees what it said and why it was rejected.
        Every rejected reply is kept in self.last_rejected.
        """
        attempts = 1
        while is_parse_failure(move):
            rec = self._record_rejection(attempts, raw, move, finish_reason)
            if attempts > self.max_parse_retries:
                break
            print(f"  [builder retry {attempts}/{self.max_parse_retries}] rejected reply "
                  f"({rec['reason']}{', hit output cap' if rec['hit_output_cap'] else ''}): "
                  f"{(raw or '')[:80]!r} -- re-prompting for format")
            if raw:
                messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": FORMAT_REMINDER})
            completion = self._create(model=self.model_name, messages=messages,
                                      temperature=0.1, **create_kwargs)
            choice = completion.choices[0] if completion and completion.choices else None
            raw = (choice.message.content or "").strip() if choice else ""
            finish_reason = getattr(choice, "finish_reason", None)
            move = self._parse_reply(raw)
            attempts += 1
        self.last_attempts = attempts
        self.last_raw_text = raw
        self.last_parse_failed = is_parse_failure(move)
        if self.last_parse_failed:
            print(f"  [builder] still unparseable after {attempts - 1} retries; recording a CLARIFY")
        return move

    def generate_move(self, director_discussion, current_state, available_blocks, oracle_moves=None, check_prompt_tokens = False) -> Dict:
        """Generate builder move with improved parsing"""
        try:
            prompt = self._with_note(self.create_builder_prompt(director_discussion, current_state, available_blocks, oracle_moves=oracle_moves,  ))
            if check_prompt_tokens: 
                self.compute_builder_prompt_section_lengths(prompt)
 
            system_content_oracle = (
                "You are a Builder in a collaborative LEGO task. "
                "You have been given VERIFIED CANDIDATE MOVES — you MUST choose exactly one from the list. "
                "Respond in the specified PLACE/REMOVE/CLARIFY format. "
                "In your CONFIRM field, write 2-3 sentences: which director(s) you followed, "
                "whether others agreed or conflicted, and why you chose this candidate."
            )

            system_content_base = (
                "You are a Builder in a collaborative LEGO task. "
                "Respond in the specified PLACE/REMOVE/CLARIFY format. "
                "In your CONFIRM field, write 2-3 sentences: which director(s) you are following, "
                "what the other directors said and whether they agreed or conflicted, "
                "and why you chose this move."
            )

            system_content = system_content_oracle if oracle_moves else system_content_base
            if self.one_line_instruction:
                system_content += ONE_LINE_INSTRUCTION
            # "You are a Builder. Respond with exactly one line in the specified format. No additional text or explanation. OLD block, slight change. 
            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt}
            ]
            self.last_attempts, self.last_raw_text, self.last_parse_failed = 1, "", False
            self.last_rejected = []
            completion = self._create(
                model=self.model_name,
                messages=list(messages),
                temperature=0.1,  # Lower temperature for more consistent formatting
                max_tokens=self.max_output_tokens,
            )

            choice = completion.choices[0] if completion and completion.choices else None
            response_text = (choice.message.content or "").strip() if choice else ""
            # The move line is found wherever it is in the reply (not just the
            # first line), then unparseable replies are re-prompted.
            move = self._parse_reply(response_text)
            return self._retry_unparsed(messages, response_text, move,
                                        finish_reason=getattr(choice, "finish_reason", None),
                                        max_tokens=self.max_output_tokens)

        except Exception as e:
            if is_config_error(e):
                print(f"  [builder] CONFIGURATION ERROR ({type(e).__name__}): {e} -- stopping instead of "
                      f"recording a clarification")
                raise
            self.last_parse_failed = True
            return {"action": "clarify", "clarification": f"Error in move generation: {str(e)}"}


    ## suggestions for further changes in builder exploration with tools;
    ## builder currently makes repetitive calls to save move; requires a change in instruction for tool use; and restrict repeated moves.
    # 0. Before simulating, check if you already simulated this exact move — if yes, skip it and try a different move instead. 
    # recorded log to verify:repeated move:  {'action': 'place', 'block': 'os', 'position': '(0,0)', 'layer': 0}

    # 1: I see my bottom left corner is empty, and I need a small yellow block there to s
    # [PROMPT] oracle_moves received: False, count=0
    # [PROMPT] oracle_moves received: False, count=0
    # [SIM input] {'action': 'place', 'block': 'os', 'position': '(0,0)', 'layer': 0}
    # DEBUG: Placed small 'os' at (0,0) layer 0
    # DEBUG: Progress calculation - target blocks: 23
    # DEBUG: Progress calculation - current blocks: 2
    # tool call results {'ok': True, 'blocks_correct': 1, 'blocks_total': 23, 'overall_progress': 0.06740280653324131, 'correctness': {'structurePlacement': False, 'sidePlacement': False}}
    # [SIM ok] blocks_correct=1/23 progress=0.067
    # [SIM input] {'action': 'place', 'block': 'os', 'position': '(0,0)', 'layer': 0}
    # DEBUG: Placed small 'os' at (0,0) layer 0
    # DEBUG: Progress calculation - target blocks: 23
    # DEBUG: Progress calculation - current blocks: 2
    # tool call results {'ok': True, 'blocks_correct': 1, 'blocks_total': 23, 'overall_progress': 0.06740280653324131, 'correctness': {'structurePlacement': False, 'sidePlacement': False}}
    # [SIM ok] blocks_correct=1/23 progress=0.067
    # [SIM input] {'action': 'place', 'block': 'ys', 'position': '(0,0)', 'layer': 0}


    ## simulated_moves = set()

    # code change suggestion: inside the tool call execution loop:

    # move_key = json.dumps(move, sort_keys=True)
    # if move_key in simulated_moves:
    #     result = {"ok": False, "error": "duplicate simulation", 
    #             "hint": "You already simulated this exact move. Try a different move."}
    # else:
    #     simulated_moves.add(move_key)
    #     result = simulate_move(game_state, move)

        
    def generate_move_with_tools(
        self,
        director_discussion: str,
        game_state,
        max_simulations: int = 3,
        oracle_moves=None,  
        check_prompt_tokens = False
    ) -> Dict:
        system_msg = {
        "role": "system",
        "content": (
            "You are a Builder agent. You may call simulate_move up to "
            f"{max_simulations} times to dry-run moves. "
            "After simulations, output ONE final move in the PLACE/REMOVE/CLARIFY text format. "
            "No JSON, no extra commentary."
            + (ONE_LINE_INSTRUCTION_TOOLS if self.one_line_instruction else "")
        )
    }
        user_msg = {
            "role": "user",
            "content": self.get_builder_prompt(
                director_discussion=director_discussion,
                current_state=game_state.current_structure,
                available_blocks=game_state.available_blocks,
                use_tools=True,
                max_simulations=max_simulations,
                oracle_moves = oracle_moves
            )
        }

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "simulate_move",
                    "description": (
                        "Dry-run a proposed move against the environment. "
                        "Returns {ok, error, metrics, correctness, resulting_structure}. "
                        "Does NOT mutate game state."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "move": {
                                "type": "object",
                                "description": (
                                    "Proposed move with keys: action (place|remove|clarify), "
                                    "block (e.g. 'gs'), position (e.g. '(0,0)'), "
                                    "layer (int), span_to (e.g. '(1,0)' or null)."
                                ),
                                "properties": {
                                    "action":   {"type": "string", "enum": ["place", "remove", "clarify"]},
                                    "block":    {"type": "string"},
                                    "position": {"type": "string"},
                                    "layer":    {"type": "integer"},
                                    "span_to":  {"type": ["string", "null"]},
                                },
                                "required": ["action", "position", "layer"]
                            }
                        },
                        "required": ["move"]
                    }
                }
            }
        ]

        messages = [system_msg, user_msg]
        tool_calls_used = 0  # tracks total individual simulate_move calls
        choice = None


        while tool_calls_used < max_simulations:
            response = self._create(
                model=self.model_name,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.1,
            )
            choice = response.choices[0]
            messages.append(choice.message)

            # No tool calls → model produced its final answer, exit loop
            if not choice.message.tool_calls:
                break

            # Count how many simulate calls this round would consume
            new_calls = len(choice.message.tool_calls)

            # If adding these would exceed the budget, stop before executing them
            if tool_calls_used + new_calls > max_simulations:
                # Discard the tool-calling assistant turn and force a final answer
                messages.pop()  # remove the tool-calling assistant message
                messages.append({
                    "role": "user",
                    "content": (
                        f"You have used {tool_calls_used}/{max_simulations} simulations. "
                        "No more simulate_move calls allowed. "
                        "Output your FINAL move now in PLACE/REMOVE/CLARIFY text format."
                    )
                })
                response = self._create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.1,
                    # No tools passed → model cannot call any
                )
                choice = response.choices[0]
                break

            # Execute the tool calls
            tool_calls_used += new_calls
            for tc in choice.message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                    move = args.get("move", args)
                    print(f"  [SIM input] {move}")  # add this
                    result = simulate_move(game_state, move)
 
                    if not result["ok"]:
                        error_msg = result['error']
                          # Extract expected span_to if present in error message
                        
                        expected_match = re.search(r'expected (\(\d,\d\))', error_msg)
                        partner_hint = (
                            f" The correct span_to is {expected_match.group(1)}."
                            if expected_match else ""
                        )
                        
                        result["hint"] = (
                            f"Move failed: {error_msg}.{partner_hint} "
                            "Fix this specific move and try again. "
                            "Do NOT submit a move that already failed in simulation."
                        )
                except Exception as e:
                    result = {"ok": False, "error": f"simulate_move exception: {e}",
                            "hint": "Exception running simulation. Fix your move format."}
                print("tool call results", result)
                # Clean log — show only what matters
                if result["ok"]:
                    print(f"  [SIM ok] blocks_correct={result.get('blocks_correct')}/{result.get('blocks_total')} progress={result.get('overall_progress', 0):.3f}")
                else:
                    print(f"  [SIM fail] {result.get('hint', 'unknown')}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })

            # If budget exactly exhausted, force final answer now
            if tool_calls_used >= max_simulations:
                messages.append({
                    "role": "user",
                    "content": (
                        f"Simulation budget exhausted ({max_simulations}/{max_simulations}). "
                        "Output your FINAL move now in PLACE/REMOVE/CLARIFY text format. "
                        "Do NOT call simulate_move again."
                    )
                })
                response = self._create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.1,
                    # No tools → hard block on further calls
                )
                choice = response.choices[0]
                break

        print(f"  [TOOL] simulate called {tool_calls_used} times this turn")
        self.last_attempts, self.last_raw_text, self.last_parse_failed = 1, "", False
        self.last_rejected = []
        if choice is None:
            self.last_parse_failed = True
            return {"action": "clarify", "clarification": "Builder loop did not execute."}

        final_text = (choice.message.content or "").strip()
        if final_text:
            move = self._parse_reply(final_text)
        else:
            move = {"action": "clarify",
                    "clarification": "Builder produced no final text after tool calls."}
        # Retries continue the same conversation (simulation results included),
        # without tools, so the model can only answer in the text format.
        if messages and messages[-1] is choice.message:
            messages.pop()   # _retry_unparsed re-adds the reply as plain text
        return self._retry_unparsed(messages, final_text, move,
                                    finish_reason=getattr(choice, "finish_reason", None),
                                    max_tokens=self.max_output_tokens)