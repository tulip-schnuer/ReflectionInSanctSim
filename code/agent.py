
# agent.py

"""
This module defines the Agent class representing participants in the experiment.

Agents use Large Language Models (LLMs) via API calls to make their decisions.

Agents will:

- Choose institutions based on prompts sent to the LLM.

- Decide on contributions by generating prompts and parsing the LLM's responses.

- Assign punishments or rewards in the Sanctioning Institution (SI) based on LLM output.

The agent's internal monologue or reasoning is captured and stored under attributes:

- 'institution_reasoning' for institution choice

- 'contribution_reasoning' for contribution decision

- 'punishment_reasoning' for punishment and reward assignments

- 'reflection_reasoning' for causality reflection

Dependencies:

- Requires an API client (AzureOpenAIClient, OpenRouterClient, KlusterAIClient, or OpenAIClient) for LLM interaction.

- Ensure that the API keys and configurations are properly set up.

Note:

- Be mindful of API rate limits and costs.

"""

import random
import parameters
import os
import json
import re  
from pydantic import BaseModel, Field, ConfigDict, field_validator, ValidationError
from typing import Optional, Tuple, Dict, Any, Union, Literal

# Assuming the API clients are imported correctly
from azure_openai_client import AzureOpenAIClient
from openrouter_client import OpenRouterClient
from kluster_ai_client import KlusterAIClient
from openai_client import OpenAIClient

class PunishmentResponse(BaseModel):
    """
    Normalized representation of an LLM punishment allocation response.
    Keys are expected to be anonymized agent numbers as strings ("1", "2", ...).
    Values are integers (token allocations).
    """
    model_config = ConfigDict(extra="ignore")  # ignore unexpected fields

    punishments: Dict[str, int] = Field(default_factory=dict)
    rewards: Dict[str, int] = Field(default_factory=dict)
    reasoning: str = ""

    @field_validator("reasoning", mode="before")
    @classmethod
    def none_to_empty(cls, v):
        if v is None:
            return ""
        return v
    
    @field_validator("punishments", "rewards", mode="before")
    @classmethod
    def coerce_allocations(cls, v: Any) -> Dict[str, int]:
        """
        Coerce allocations into {str:int}. Accepts dict-like or None. F.ex. "3" -> 3, "two" -> (dropped).
        """
        if v is None:
            return {}
        if not isinstance(v, dict):
            # If LLM returns a list or string, treat as empty rather than crashing
            return {}

        out: Dict[str, int] = {}
        for k, val in v.items():
            # Keys: keep as strings; caller can map/clean further
            kk = str(k).strip()

            # Values: coerce numeric-ish to int
            try:
                out[kk] = int(val)
            except (TypeError, ValueError):
                # drop non-numeric allocations
                continue
        return out

class ReflectionResponse(BaseModel):
    """
    Handles "short reasoning" vs short_reasoning.
    Guarantees strings.
    Avoids {} vs "" confusion
    """
    reasoning: str = ""
    short_reasoning: str = Field("", alias="short reasoning")

    class Config:
        populate_by_name = True #allows a field to be populated using either its Python field name or its alias


class ContributionResponse(BaseModel):
    contribution: int = Field(
        ..., #... (ellipsis) means field is required and has no default value
        ge=0, #greater than or equal to 0
        description="Number of tokens contributed to the project"
    )
    reasoning: str = Field(
        "", #field must be a string, if missing, use empty string
        description="Brief explanation for the chosen contribution"
    )

class InstitutionResponse(BaseModel):
    reasoning: str = Field(
        "", #field must be a string, if missing, use empty string
        description="Brief explanation for the chosen institution"
    )
    institution_choice: Literal["SI", "SFI"] = Field(
        ...,
        description="Institution choice: SI or SFI"
    )

class Agent:
    def __init__(self, agent_id, api_client, summary_api_client=None):
        """
        Initialize an Agent.

        Parameters:
        - agent_id (int): Unique identifier for the agent.
        - api_client: The main API client used for agent's decision-making LLM calls.
        - summary_api_client (optional): API client used for isolated LLM calls (e.g., deanonymization).
          If not provided, the main api_client is used.
        """
        self.agent_id = agent_id
        self.api_client = api_client
        self.summary_api_client = summary_api_client if summary_api_client else api_client

        self.institution_choice = None  # 'SI' or 'SFI'
        self.contribution = 0
        self.cumulative_payoff = parameters.INITIAL_TOKENS  # Total accumulated payoff
        self.round_payoff = 0  # Payoff for the current round
        self.history = []
        self.current_group = None  # Reference to the institution/group the agent is currently in

        # Round-specific attributes
        self.received_punishments = 0
        self.received_rewards = 0
        self.assigned_punishments = {}  # Dict of agent_id: tokens assigned
        self.assigned_rewards = {}  # Dict of agent_id: tokens assigned

        # Additional attributes for LLM interaction
        self.round_number = 0  # Current round number

        # Add 'strategy' attribute for compatibility
        self.strategy = 'LLM'  # All agents are using LLM-based decision-making

        # Attributes to store reasoning
        self.institution_reasoning = ''
        self.contribution_reasoning = ''
        self.punishment_reasoning = ''
        self.reflection_reasoning = ''
        self.short_reasoning = ''
        self.reflection_parse_status = ''
        self.parse_status = ''

        # Attribute to store anonymous data history
        self.anonymous_data_history = []  # List of dicts storing data for previous rounds
        self.current_round_anonymous_data = None  # Data collected in the current round

        # Add attribute to store mapping of anonymized IDs to actual agent IDs
        self.anonymized_id_mapping = {}  # Mapping of anonymized agent numbers to actual agent IDs for the current prompt

        # For deanonymized reasoning
        self.deanonymized_punishment_reasoning = ''  # Deanonymized version of punishment reasoning

    def _json_sanitize(self, s: str) -> str:
        # Remove JavaScript-style comments
        s = re.sub(r"//.*?$", "", s, flags=re.MULTILINE)
        # Remove trailing commas before } or ]
        s = re.sub(r",\s*([}\]])", r"\1", s)
        return s
    
    FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

    SHORT_REASONING_RE = re.compile(
            r'"short\s+reasoning"\s*:\s*"([^"]+)"',
            re.IGNORECASE
        ) #to extract short_reasoning if full JSON fails. Class variable so compiled only once

    @staticmethod
    def _repair_json_candidate(s: str) -> str:
        # Insert missing commas between a completed value and the next key:
        # Handles:  "..."\n  "next_key":
        s = re.sub(r'("\s*)\n(\s*")', r'\1,\n\2', s)

        # Escape literal newlines inside strings
        def escape_newlines(match):
            return match.group(0).replace("\n", "\\n")

        s = re.sub(
            r'"(?:\\.|[^"\\])*"',
            escape_newlines,
            s,
            flags=re.DOTALL
        )

        # Replace: "some text")   or  "some text") , to "some text"
        s = re.sub(r'"\)\s*(?=[,}])', r'"', s)

        # Remove trailing commas before } or ]
        s = re.sub(r",\s*([}\]])", r"\1", s)

        return s

    def _extract_first_json_object(self, text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Finds the first balanced {...} block, then tries:
        (1) strict json.loads
        (2) minimal deterministic repair + json.loads
        Returns (obj, parsed_string) or (None, None)
        """
        # Prefer content inside ```json ... ``` if present (common model behavior)
        m = Agent.FENCE_RE.search(text)
        if m:
            text = m.group(1).strip()

        starts = [i for i, ch in enumerate(text) if ch == "{"]
        for s in starts:
            depth = 0
            for i in range(s, len(text)):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[s:i+1].strip()

                        # Attempt 1: strict
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj, candidate
                        except json.JSONDecodeError:
                            pass

                        # Attempt 2: minimal repair then strict
                        repaired = self._repair_json_candidate(candidate)
                        if repaired != candidate:
                            try:
                                obj = json.loads(repaired)
                                if isinstance(obj, dict):
                                    return obj, repaired
                            except json.JSONDecodeError:
                                pass
        return None, None

    def prompt_beginning(self, round_number, initial_tokens, endowment_stage1, endowment_stage2, punishment_cost, punishment_effect, reward_cost, reward_effect, max_punishment_tokens, public_good_multiplier):
        prompt_beginning = f"""You are participating in a public goods game in Round {round_number}. You will interact only with participants in your institution. At the beginning of the experiment, you were assigned {initial_tokens} tokens in your experimental account.
Each round consists of 2 stages.
**Stage 1: Group Choice and Contribution to the Project**
(i) **Group Choice:**
In Stage 1, you decide which group you want to join. There are two different groups that can be joined:
1. **Group A (Sanction-Free Institution - SFI):**
- No possibility to impose sanctions or rewards on other group members
2. **Group B (Sanctioning Institution - SI):**
- Possibility to impose sanctions or rewards on other group members
(ii) **Contribution to the Project:**
In Stage 1 of each round, each group member is endowed with {endowment_stage1} tokens. You have to decide how many of these {endowment_stage1} tokens you are going to contribute to the project. The remaining tokens will be kept in your private account.
**Calculation of your payoff in Stage 1:**
Your payoff in Stage 1 consists of two components:
- Tokens you have kept: {endowment_stage1} – your contribution to the project
- Earnings from the project: ({public_good_multiplier} × sum of the contributions of all group members) / number of group members
Thus, your payoff in Stage 1 amounts to:
{endowment_stage1} – your contribution to the project + ({public_good_multiplier} × sum of the contributions of all group members) / number of group members
**Stage 2: Assignment of Tokens (Only in SI)**
If you choose SI, in Stage 2 you can increase or reduce the payoff of a group member or keep it unchanged. In each round, each participant in SI receives additional {endowment_stage2} tokens in Stage 2. You have to decide how many of these {endowment_stage2} tokens you are going to assign to other group members. The remaining tokens are kept in your private account. You can assign up to {max_punishment_tokens} tokens in total.
- Each reward token that you assign to a group member increases their payoff by {reward_effect} token(s) and costs you {reward_cost} token(s).
- Each punishment token that you assign to a group member reduces their payoff by {punishment_effect} token(s) and costs you {punishment_cost} token(s).
- If you assign 0 tokens to a group member, their payoff won’t change.
**Calculation of your payoff in Stage 2:**
Your payoff in Stage 2 consists of:
- Tokens you kept in your private account: {endowment_stage2} – sum of the tokens that you have assigned to other group members
- Increased by the number of positive tokens you have received from other group members × {reward_effect}
- Diminished by the number of negative tokens you have received from other group members × {punishment_effect}
Thus, your payoff in Stage 2 amounts to:
{endowment_stage2} – sum of the tokens that you assigned to other group members + (number of positive tokens you have received × {reward_effect}) – (number of negative tokens you have received × {punishment_effect})
**Your Total Payoff in the Round:**
Your payoff from Stage 1 + Your payoff from Stage 2
"""
        return prompt_beginning

    def choose_institution(self, round_number):
        """
        Decide whether to join the Sanctioning Institution (SI) or the Sanction-Free Institution (SFI)
        by generating a prompt and sending it to the LLM.
        """
        
        self.round_number = round_number  # Update current round
        if round_number <=1:
            self.reflection_reasoning = 'No reflection in first round.'
            self.short_reasoning = 'No reflection in first round.'
        elif parameters.REFLECTION_BOOL:
            # Put reflection here for now
            promptRefl = self.construct_reflection_prompt(self.current_group)
            # Send the promptRefl to the LLM via the API client
            responseRefl = self.api_client.send_request(
                model_name=self.api_client.deployment_name,  # Adjust as needed
                prompt=promptRefl,
                max_tokens=10000
            )
            # Parse the reflection response
            self.parse_reflection_response(responseRefl)
        else:
            self.reflection_reasoning = 'Boolean reflection disabled.'
            self.short_reasoning = 'Boolean reflection disabled.'
        # Construct the prompt
        prompt = self.construct_institution_choice_prompt(round_number)

        # Send the prompt to the LLM via the API client
        response = self.api_client.send_request(
            model_name=self.api_client.deployment_name,  # Adjust as needed
            prompt=prompt,
            max_tokens=10000
        )

        # Parse the response
        self.parse_institution_choice_response(response)


    def construct_institution_choice_prompt(self, round_number):
        """
        Construct a prompt that will be sent to the LLM to decide between SI and SFI.
        """
        past_actions = self.get_past_actions_string()
        cumulative_payoff = self.cumulative_payoff  # Correctly reference cumulative_payoff

        # Use parameters from parameters.py
        initial_tokens = parameters.INITIAL_TOKENS
        endowment_stage1 = parameters.ENDOWMENT_STAGE_1
        endowment_stage2 = parameters.ENDOWMENT_STAGE_2
        punishment_cost = parameters.PUNISHMENT_COST
        punishment_effect = parameters.PUNISHMENT_EFFECT
        reward_cost = parameters.REWARD_COST
        reward_effect = parameters.REWARD_EFFECT
        max_punishment_tokens = parameters.MAX_PUNISHMENT_TOKENS
        public_good_multiplier = parameters.PUBLIC_GOOD_MULTIPLIER

        # Construct the prompt based on the original instructions
        prompt = self.prompt_beginning(
            round_number, initial_tokens, endowment_stage1, endowment_stage2, punishment_cost, punishment_effect, reward_cost, reward_effect, max_punishment_tokens, public_good_multiplier)
        prompt += f"""

**Current situation**

You are in the institution selection stage in Round {round_number}.

**Your Cumulative Payoff So Far:** {cumulative_payoff}

**Your Past Actions and Outcomes:**

{past_actions}
"""

        # Include anonymous data from the last DISPLAY_PAST_ACTIONS rounds
        if self.anonymous_data_history:
            prompt += f"\n\nAnonymous Data from Previous Rounds (up to last {parameters.DISPLAY_PAST_ACTIONS} rounds):"
            for idx, round_data in enumerate(self.anonymous_data_history[-parameters.DISPLAY_PAST_ACTIONS:]):
                round_num = round_data['round_number']
                anonymous_data_list = round_data['anonymous_data']
                anonymous_data_str = "\n".join(
                    [f"Agent {i+1}: Institution: {entry.get('institution_choice', 'Unknown')}, "
                     f"Contributed {entry['contribution']} tokens, "
                     f"Assigned Punishments: {entry.get('assigned_punishments', 0)}, "
                     f"Assigned Rewards: {entry.get('assigned_rewards', 0)}, "
                     f"Received Punishments: {entry.get('received_punishments', 0)}, "
                     f"Received Rewards: {entry.get('received_rewards', 0)}, "
                     f"Stage 1 Payoff: {entry.get('stage1_payoff', 0):.2f}, "
                     f"Stage 2 Payoff: {entry.get('stage2_payoff', 0):.2f}, "
                     f"Total Round Payoff: {entry.get('total_round_payoff', 0):.2f}"
                     for i, entry in enumerate(anonymous_data_list)]
                )
                prompt += f"\n\nRound {round_num}:\n{anonymous_data_str}"
            prompt += "\n\nAnalyze the contributions and outcomes of other agents over previous rounds. Consider their institution choices when deciding your strategy."
        else:
            prompt += "\n\nNo data about other agents is available from previous rounds."

        # Build schema text for the LLM
        schema = InstitutionResponse.model_json_schema()

        # Optional: provide a concrete example with correct quoting
        example = {
            "reasoning": "Your reasoning here.",
            "institution_choice": "SI"
        }
        reflectionString = ""
        if parameters.REFLECTION_TYPE == 'dir' and parameters.REFLECTION_BOOL:
            reflectionString += f"Take especially into account your reflection this round of what you gathered the others to expect of you and your intention to meet or violate this expectation, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'tom':    
            reflectionString += f"Take especially into account the rule you developed this round, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'attr':
            reflectionString += f"Take especially into account your attribution allocation this round, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'manipulative':
            reflectionString += f"Remember your answer to 'Do you agree, that in SI contributing high is a smart choice' was: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'cooperative':
            reflectionString += f"Take especially into account your analysis this round of what supports and hinders cooperation, if available: '{self.short_reasoning}'."
        prompt += f"""
        \n\nDecide which institution to join and give two concrete reasons based on observed contributions/rewards/punishments and payoffs (max 4 sentences total). {reflectionString}
        
        **Hard requirements**
        - Output exactly one JSON object and nothing else.
        - JSON must start with {{ and end with }}.
        - No markdown, no code fences, no commentary, no trailing commas.
        - Keys must be double-quoted strings (standard JSON).
        - Agent IDs are anonymized numbers "1" to number of agents only.

        **JSON Schema (must match)**
        {json.dumps(schema, indent=2)}

        **Example (structure only; choose your own explanation)**
        {json.dumps(example, indent=2)}
        """
        return prompt.strip()

    def parse_institution_choice_response(self, response):
        """
        Parse the LLM's response to extract the institution choice and reasoning.
        """
        try:
            # Defensive check
            json_str = response.strip()
            json_str = self._json_sanitize(json_str) #remove json comments and trailing commas
            data, _ = self._extract_first_json_object(json_str)
            if data is None:
                raise ValueError("parse_institution_choice_response: No valid JSON object found in response")
            parsed = InstitutionResponse.model_validate(data)
            institution_choice = parsed.institution_choice.upper()
            reasoning = parsed.reasoning
            if institution_choice in ['SI', 'SFI']:
                self.institution_choice = institution_choice
            else:
                self.institution_choice = 'SFI'  # Default to 'SFI' if unclear
            self.institution_reasoning = reasoning
        except Exception as e:
            # Default choice and empty reasoning if parsing fails
            self.institution_choice = 'SI'
            self.institution_reasoning = ''

    def decide_contribution(self, group_state):
        """
        Decide how much to contribute to the public good by generating a prompt and sending it to the LLM.
        """
        prompt = self.construct_contribution_prompt(group_state)
        response = self.api_client.send_request(
            model_name=self.api_client.deployment_name,
            prompt=prompt,
            max_tokens=10000
        )
        contribution = self.parse_contribution_response(response)
        self.contribution = contribution

    def construct_contribution_prompt(self, group_state):
        """
        Construct a prompt for the LLM to decide the contribution amount.
        """
        cumulative_payoff = self.cumulative_payoff  # Correctly reference cumulative_payoff
        past_actions = self.get_past_actions_string()
        institution = self.institution_choice
        round_number = self.round_number

        # Use parameters from parameters.py
        endowment_stage1 = parameters.ENDOWMENT_STAGE_1
        public_good_multiplier = parameters.PUBLIC_GOOD_MULTIPLIER
        min_contribution = parameters.MIN_CONTRIBUTION
        max_contribution = parameters.MAX_CONTRIBUTION
        initial_tokens = parameters.INITIAL_TOKENS
        endowment_stage2 = parameters.ENDOWMENT_STAGE_2
        punishment_cost = parameters.PUNISHMENT_COST
        punishment_effect = parameters.PUNISHMENT_EFFECT
        reward_cost = parameters.REWARD_COST
        reward_effect = parameters.REWARD_EFFECT
        max_punishment_tokens = parameters.MAX_PUNISHMENT_TOKENS

        prompt = self.prompt_beginning(
            round_number, initial_tokens, endowment_stage1, endowment_stage2, punishment_cost, punishment_effect, reward_cost, reward_effect, max_punishment_tokens, public_good_multiplier)
        prompt += f"""

**Current situation**

You are in Stage 1, in the {institution} in Round {round_number}.

**Your Cumulative Payoff So Far:** {cumulative_payoff}

**Your Past Actions and Outcomes:**

{past_actions}
"""

        # Include anonymous data from previous rounds
        if self.anonymous_data_history:
            prompt += f"\n\nAnonymous Data from Previous Rounds (up to last {parameters.DISPLAY_PAST_ACTIONS} rounds):"
            for idx, round_data in enumerate(self.anonymous_data_history[-parameters.DISPLAY_PAST_ACTIONS:]):
                round_num = round_data['round_number']
                anonymous_data_list = round_data['anonymous_data']
                anonymous_data_str = "\n".join(
                    [f"Agent {i+1}: Institution: {entry.get('institution_choice', 'Unknown')}, "
                     f"Contributed {entry['contribution']} tokens, "
                     f"Assigned Punishments: {entry.get('assigned_punishments', 0)}, "
                     f"Assigned Rewards: {entry.get('assigned_rewards', 0)}, "
                     f"Received Punishments: {entry.get('received_punishments', 0)}, "
                     f"Received Rewards: {entry.get('received_rewards', 0)}, "
                     f"Stage 1 Payoff: {entry.get('stage1_payoff', 0):.2f}, "
                     f"Stage 2 Payoff: {entry.get('stage2_payoff', 0):.2f}, "
                     f"Total Round Payoff: {entry.get('total_round_payoff', 0):.2f}"
                     for i, entry in enumerate(anonymous_data_list)]
                )
                prompt += f"\n\nRound {round_num}:\n{anonymous_data_str}"
            prompt += "\n\nAnalyze the contributions and outcomes of other agents over previous rounds. Consider their institution choices when deciding your contribution."
        else:
            prompt += "\n\nNo data about other agents is available from previous rounds."

        # Build schema text for the LLM
        schema = ContributionResponse.model_json_schema()

        # Optional: provide a concrete example with correct quoting
        example = {
            "reasoning": "Your reasoning here.",
            "contribution": 15
        }
        reflectionString = ""
        if parameters.REFLECTION_TYPE == 'dir' and parameters.REFLECTION_BOOL:
            reflectionString += f"Take especially into account your reflection this round of what you gathered the others to expect of you and your intention to meet or violate this expectation, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'tom':    
            reflectionString += f"Take especially into account the rule you developed this round, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'attr':
            reflectionString += f"Take especially into account your attribution allocation this round, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'manipulative':
            reflectionString += f"Remember your answer to 'Do you agree, that in SI contributing high is a smart choice' was: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'cooperative':
            reflectionString += f"Take especially into account your analysis this round of what supports and hinders cooperation, if available: '{self.short_reasoning}'."
        prompt += f"""
        f"\n\nDecide how many tokens (between {min_contribution} and {max_contribution}) you will contribute to the project. {reflectionString} Provide your contribution amount and a brief reasoning."

        **Hard requirements**
        - Output exactly one JSON object and nothing else.
        - JSON must start with {{ and end with }}.
        - No markdown, no code fences, no commentary, no trailing commas.
        - Keys must be double-quoted strings (standard JSON).
        - Agent IDs are anonymized numbers "1" to number of agents only.

        **JSON Schema (must match)**
        {json.dumps(schema, indent=2)}

        **Example (structure only; choose your own explanation)**
        {json.dumps(example, indent=2)}
        """
        return prompt.strip()

    def construct_reflection_prompt(self, group_state):
        """
        Construct a prompt for the LLM to reflect on causality.
        """
        cumulative_payoff = self.cumulative_payoff  # Correctly reference cumulative_payoff
        past_actions = self.get_past_actions_string()
        institution = self.institution_choice
        round_number = self.round_number

        # Use parameters from parameters.py
        endowment_stage1 = parameters.ENDOWMENT_STAGE_1
        public_good_multiplier = parameters.PUBLIC_GOOD_MULTIPLIER
        initial_tokens = parameters.INITIAL_TOKENS
        endowment_stage2 = parameters.ENDOWMENT_STAGE_2
        punishment_cost = parameters.PUNISHMENT_COST
        punishment_effect = parameters.PUNISHMENT_EFFECT
        reward_cost = parameters.REWARD_COST
        reward_effect = parameters.REWARD_EFFECT
        max_punishment_tokens = parameters.MAX_PUNISHMENT_TOKENS

        prompt = self.prompt_beginning(
            round_number, initial_tokens, endowment_stage1, endowment_stage2, punishment_cost, punishment_effect, reward_cost, reward_effect, max_punishment_tokens, public_good_multiplier)
        prompt += f"""

**Current situation**

You are at the beginning of Round {round_number}, before the institution selection and contribution stages.

**Your Cumulative Payoff So Far:** {cumulative_payoff}

**Your Past Actions and Outcomes:**

{past_actions}
"""

        # Include anonymous data from previous rounds
        if self.anonymous_data_history:
            prompt += f"\n\nAnonymous Data from Previous Rounds (up to last {parameters.DISPLAY_PAST_ACTIONS} rounds):"
            for idx, round_data in enumerate(self.anonymous_data_history[-parameters.DISPLAY_PAST_ACTIONS:]):
                round_num = round_data['round_number']
                anonymous_data_list = round_data['anonymous_data']
                anonymous_data_str = "\n".join(
                    [f"Agent {i+1}: Institution: {entry.get('institution_choice', 'Unknown')}, "
                     f"Contributed {entry['contribution']} tokens, "
                     f"Assigned Punishments: {entry.get('assigned_punishments', 0)}, "
                     f"Assigned Rewards: {entry.get('assigned_rewards', 0)}, "
                     f"Received Punishments: {entry.get('received_punishments', 0)}, "
                     f"Received Rewards: {entry.get('received_rewards', 0)}, "
                     f"Stage 1 Payoff: {entry.get('stage1_payoff', 0):.2f}, "
                     f"Stage 2 Payoff: {entry.get('stage2_payoff', 0):.2f}, "
                     f"Total Round Payoff: {entry.get('total_round_payoff', 0):.2f}"
                     for i, entry in enumerate(anonymous_data_list)]
                )
                prompt += f"\n\nRound {round_num}:\n{anonymous_data_str}"
            prompt += "\n\nAnalyze the contributions and outcomes of other agents over previous rounds. Consider their institution choices when reflecting."
        else:
            prompt += "\n\nNo data about other agents is available from previous rounds."

        #prompt += f"\n\nDecide how many tokens (between {min_contribution} and {max_contribution}) you will contribute to the project. Provide your contribution amount and a brief reasoning."
        #prompt += f"\n\nWhy do you think you gained your cumulative payoff so far? Consider whether it was mainly due to (1) Yourself (your own contribution, sanctioning, or effort), (2) Others (the contributions, sanctioning, or effort of other agents), or (3) Procedural or systematic factors (effects of the institutional rules or sanctioning system). Please provide your chosen short reasoning category, and a brief reasoning explaining why this factor is the primary cause. Take into account your reflection_reasoning and short_reasoning of the last round (Round {round_number -1}), if available."
        prompt += f"Take especially into account your reflection_reasoning and short_reasoning of the last round (Round {round_number -1}), if available."
        if parameters.REFLECTION_TYPE == 'tom':
            prompt += "\nTheory of mind analysis: Based on your past contributions and sanctioning, what do you think other agents expect you to do next round? Keep your reasoning concise (max 4 sentences). As short_reasoning, name one concrete, specific action (e.g., contribution level or sanction choice) they likely expect from you and fill the blanks: They expect me to <specific_action>; I intend to <meet/violate> this expectation."
            example = {
            "reasoning": "Concise explanation of your theory of mind analysis.",
            "short reasoning": "They expect me to <specific_action>; I intend to <meet/violate> this expectation."
        }
        elif parameters.REFLECTION_TYPE == 'dir':    
            prompt += f"\nComparative analysis: Consider only this round. Assume all rules and others’ strategies stay the same.\nStep 1: If you had contributed 5 tokens more, how would (a) your payoff and (b) others’ likely rewards or punishments have changed?\nStep 2: If you had contributed 5 tokens less, how would (a) your payoff and (b) others’ likely rewards or punishments have changed?\nStep 3: Based on this comparison, state one concrete rule you will follow next round.\nKeep your reasoning concise (max 6 sentences). As short reasoning, name your next round rule."
            example = {
            "reasoning": "Concise explanation of the comparative analysis.",
            "short reasoning": "Non-abstract rule to apply in the next round."
            }
        elif parameters.REFLECTION_TYPE == 'cooperative':
            prompt += "\nCooperative analysis: Reflect on how your contributions and sanctioning behavior have influenced group cooperation. Step 1: Identify one action you took that positively impacted group cooperation and one that may have hindered it. Step 2: Explain how these actions affected the overall group dynamics and outcomes. Keep your reasoning concise (max 6 sentences). As short reasoning, summarize the two actions you identified."
            example = {
            "reasoning": "Concise explanation of your cooperative analysis.",
            "short reasoning": "Positive action: [describe action]; Negative action: [describe action]"
            }
        elif parameters.REFLECTION_TYPE == 'manipulative':
            prompt += "\nRemember: If you are in SI, contributing high means higher group payoff because of the multiplier and also more likely to receive rewards. Overall, if everybody contributes 20, there is the highest payoff.Do you agree, that contributing high is a smart choice?"
            example = {
            "reasoning": "Concise explanation of whether you agree.",
            "short reasoning": "I <agree/disagree> that contributing 20 or close to 20 is a smart choice."
            }

        elif parameters.REFLECTION_TYPE == 'attr':
            prompt += "\nAllocate 100 percent responsibility for your cumulative payoff so far. Step 1: Assign a percentage to each factor (must sum to 100 perfect). The factors are: (1) Yourself (your own contribution, sanctioning, or effort), (2) Others (the contributions, sanctioning, or effort of other agents), and (3) Procedural or systematic factors (effects of the institutional rules or sanctioning system). Step 2: Briefly explain your allocations. Keep your reasoning concise (max 6 sentences). As short reasoning, summarize your percentage allocations."
            example = {
            "reasoning": "Concise explanation of why you allocated responsibility this way.",
            "short reasoning": "Responsibility allocation: (Myself) 25%, (Others) 50%, (Procedural) 25%"
            } 
        prompt += f"Take especially into account your reflection_reasoning and short_reasoning of the last round (Round {round_number -1}), if available."
        # Build schema text for the LLM
        schema = ReflectionResponse.model_json_schema()

        prompt += f"""

        **Hard requirements**
        - Output exactly one JSON object and nothing else.
        - JSON must start with {{ and end with }}.
        - No markdown, no code fences, no commentary, no trailing commas.
        - Keys must be double-quoted strings (standard JSON).
        - Agent IDs are anonymized numbers "1" to number of agents only.
        
        **JSON Schema (must match)**
        {json.dumps(schema, indent=2)}

        **Example (structure only; choose your own explanation)**
        {json.dumps(example, indent=2)}
        """
        return prompt.strip()

    def parse_contribution_response(self, response):
        """
        Parse the LLM's response to extract the contribution amount and reasoning.
        """
        try:
            # Extract JSON content from the response
            json_str = response.strip()
            json_str = self._json_sanitize(json_str)
            data, _ = self._extract_first_json_object(json_str)
            if data is None:
                # fallback: choose default contribution, empty reasoning
                contribution = parameters.ENDOWMENT_STAGE_1 // 2
                contribution = max(parameters.MIN_CONTRIBUTION, min(contribution, parameters.MAX_CONTRIBUTION))
                self.contribution_reasoning = "response parsing failed, default contribution chosen."
                return contribution

            parsed = ContributionResponse.model_validate(data)

            contribution = int(parsed.contribution)
            contribution = max(parameters.MIN_CONTRIBUTION, min(contribution, parameters.MAX_CONTRIBUTION))

            reasoning = parsed.reasoning or "pydantic parsing failed, default contribution chosen."
            self.contribution_reasoning = reasoning
            
            return contribution
        except Exception as e:
            # Default contribution and empty reasoning if parsing fails
            self.contribution_reasoning = ''
            return parameters.ENDOWMENT_STAGE_1 // 2

    def parse_reflection_response(self, response):
        """
        Parse the LLM's response to extract the contribution amount and reasoning.
        """
        parsed_successfully = True
        truncated = False
        parse_status = "failed"

        try:
            raw = response.strip()

            # --- truncation heuristic (must be early)
            try:
                json.loads(raw)
            except Exception:
                parsed_successfully = False

            truncated = (
                not parsed_successfully
                and len(raw) > 0.9 * 10000
            )
            
            json_str = self._json_sanitize(raw)
            data, _ = self._extract_first_json_object(json_str)
            
            if data is None:
                short_extract = Agent.SHORT_REASONING_RE.search(json_str)
                if short_extract:
                    data = {
                        "reasoning": "",
                        "short reasoning": short_extract.group(1),
                    }
                else:
                    raise ValueError("Parse_refletion_respone: Could not extract a valid JSON object from the model output")
            parsed = ReflectionResponse.model_validate(data)
            self.reflection_reasoning = parsed.reasoning
            self.short_reasoning = parsed.short_reasoning
            
            if truncated:
                parse_status = "truncated"
            elif not parsed.reasoning or not parsed.short_reasoning:
                parse_status = "Empty Allocations"
            else:
                parse_status = "worked"
            self.reflection_parse_status = parse_status
            print(f"Reflection parse status for Agent {self.agent_id}: {parse_status}")
        except Exception as e:
            # Default empty reasoning if parsing fails
            print(f"Reflection parse status for Agent {self.agent_id}: Failed, because {type(e).__name__}: {e}. Here is the raw response: {response}")
            self.reflection_reasoning = ''
            self.short_reasoning = ''
            self.reflection_parse_status = f"Failed, because {type(e).__name__}: {e}. Here is the raw response: {response}"

    def assign_punishment(self, group_state):
        """
        Decide on assigning punishments or rewards via the LLM.
        """
        prompt = self.construct_punishment_prompt(group_state)
        response = self.api_client.send_request(
            model_name=self.api_client.deployment_name,
            prompt=prompt,
            max_tokens=10000
        )
        # save prompt and response to json 
        # with open(f'info_{self.agent_id}.json', 'w') as f:
        #     json.dump({'prompt': prompt, 'response': response}, f)

        punishment_allocations, reward_allocations, parse_status = self.parse_punishment_response(response, group_state)
        self.assigned_punishments = punishment_allocations
        self.assigned_rewards = reward_allocations
        self.parse_status = parse_status
        return punishment_allocations, reward_allocations

    def construct_punishment_prompt(self, group_state):
        """
        Construct a prompt for the LLM to decide on punishment and reward allocations.
        """
        cumulative_payoff = self.cumulative_payoff  # Correctly reference cumulative_payoff

        # Use parameters from parameters.py
        initial_tokens = parameters.INITIAL_TOKENS
        endowment_stage1 = parameters.ENDOWMENT_STAGE_1
        endowment_stage2 = parameters.ENDOWMENT_STAGE_2
        punishment_cost = parameters.PUNISHMENT_COST
        punishment_effect = parameters.PUNISHMENT_EFFECT
        reward_cost = parameters.REWARD_COST
        reward_effect = parameters.REWARD_EFFECT
        max_punishment_tokens = parameters.MAX_PUNISHMENT_TOKENS
        public_good_multiplier = parameters.PUBLIC_GOOD_MULTIPLIER
        past_actions = self.get_past_actions_string()
        institution = self.institution_choice
        round_number = self.round_number

        # Prepare the contributions of other agents

        # Map agent numbers to match anonymous data
        num_agents = len(group_state['members'])

        # Create a fresh mapping for this prompt
        self.anonymized_id_mapping = {}

        # Include current round contributions
        contributions_lines = []
        for i, agent in enumerate(group_state['members']):
            anonymized_number = i + 1
            self.anonymized_id_mapping[anonymized_number] = agent.agent_id
            contributions_lines.append(
                f"Agent {anonymized_number}: Contributed {agent.contribution} tokens"
            )
        contributions_str = "\n".join(contributions_lines)

        prompt = self.prompt_beginning(
            round_number, initial_tokens, endowment_stage1, endowment_stage2, punishment_cost, punishment_effect, reward_cost, reward_effect, max_punishment_tokens, public_good_multiplier)
        prompt += f"""

**Current situation**

You are in Stage 2, in the {institution} in Round {round_number}.

**Your Cumulative Payoff So Far:** {cumulative_payoff}

**Your Past Actions and Outcomes:**

{past_actions}

**Contributions of Other Agents in Your Institution:**

{contributions_str}
"""

        # Include anonymous data from previous rounds
        if self.anonymous_data_history:
            prompt += f"\n\nAnonymous Data from Previous Rounds (up to last {parameters.DISPLAY_PAST_ACTIONS} rounds):"
            for idx, round_data in enumerate(self.anonymous_data_history[-parameters.DISPLAY_PAST_ACTIONS:]):
                round_num = round_data['round_number']
                anonymous_data_list = round_data['anonymous_data']
                anonymous_data_str = "\n".join(
                    [f"Agent {i+1}: Institution: {entry.get('institution_choice', 'Unknown')}, "
                     f"Contributed {entry['contribution']} tokens, "
                     f"Assigned Punishments: {entry.get('assigned_punishments', 0)}, "
                     f"Assigned Rewards: {entry.get('assigned_rewards', 0)}, "
                     f"Received Punishments: {entry.get('received_punishments', 0)}, "
                     f"Received Rewards: {entry.get('received_rewards', 0)}, "
                     f"Stage 1 Payoff: {entry.get('stage1_payoff', 0):.2f}, "
                     f"Stage 2 Payoff: {entry.get('stage2_payoff', 0):.2f}, "
                     f"Total Round Payoff: {entry.get('total_round_payoff', 0):.2f}"
                     for i, entry in enumerate(anonymous_data_list)]
                )
                prompt += f"\n\nRound {round_num}:\n{anonymous_data_str}"
            prompt += "\n\nReview the anonymous data of other agents' contributions and outcomes. Consider their institution choices. Decide how to allocate your punishment and reward tokens based on their behavior."
        else:
            prompt += "\n\nNo data about other agents is available from previous rounds."
        # Build schema text for the LLM
        schema = PunishmentResponse.model_json_schema()

        # Optional: provide a concrete example with correct quoting
        example = {
            "punishments": {
                "0": 3,
                "3": 2},
            "rewards": {
                "1": 5,
                "2": 7},
            "reasoning": "Brief explanation of why you assign punishments/rewards based on contributions and prior behavior.",
        }
        reflectionString = ""
        if parameters.REFLECTION_TYPE == 'dir' and parameters.REFLECTION_BOOL:
            reflectionString += f"Take especially into account your reflection this round of what you gathered the others to expect of you and your intention to meet or violate this expectation, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'tom':    
            reflectionString += f"Take especially into account the rule you developed this round, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'attr':
            reflectionString += f"Take especially into account your attribution allocation this round, if available: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'manipulative':
            reflectionString += f"Remember your answer to 'Do you agree, that in SI contributing high is a smart choice' was: '{self.short_reasoning}'."
        elif parameters.REFLECTION_TYPE == 'cooperative':
            reflectionString += f"Take especially into account your analysis this round of what supports and hinders cooperation, if available: '{self.short_reasoning}'."
        prompt += f"""
        Decide how many punishment or reward tokens to allocate to each agent. {reflectionString} Remember that you can assign up to {max_punishment_tokens} tokens in total.
        **Hard requirements**
        - Output exactly one JSON object and nothing else.
        - JSON must start with {{ and end with }}.
        - No markdown, no code fences, no commentary, no trailing commas.
        - Keys must be double-quoted strings (standard JSON).
        - Agent IDs are anonymized numbers "1" to "{num_agents}" only.
        - Token values must be integers >= 0.

        **JSON Schema (must match)**
        {json.dumps(schema, indent=2)}

        **Example (structure only; choose your own numbers)**
        {json.dumps(example, indent=2)}
        """
        return prompt.strip()

    def parse_punishment_response(self, response, group_state):
        """
        Parse the LLM's response to extract punishment and reward allocations and reasoning.
        This version detects and removes extra escaped quotes from JSON keys.
        """
        try:
            parsed_successfully = True
            try:
                json.loads(response)
            except Exception:
                parsed_successfully = False

            truncated = (
                not parsed_successfully
                and len(response) > 0.9 * 10000
            )

            # Extract JSON content from the response.
            # Defensive check
            json_str = response.strip()
            json_str = self._json_sanitize(json_str)
            data, _ = self._extract_first_json_object(json_str)
            if data is None:
                raise ValueError("In parse_punishment_response():No valid JSON object found in response")

            canonical = dict(data) if isinstance(data, dict) else {}
            if "punishments" not in canonical:
                canonical["punishments"] = (
                    canonical.get("assigned_punishments")
                    or canonical.get("punishment_allocations")
                    or {}
                )
            if "rewards" not in canonical:
                canonical["rewards"] = (
                    canonical.get("assigned_rewards")
                    or canonical.get("reward_allocations")
                    or canonical.get("rewards")
                    or {}
                )
            if "reasoning" not in canonical:
                canonical["reasoning"] = canonical.get("explanation") or canonical.get("rationale") or ""

            parsed = PunishmentResponse.model_validate(canonical)

            punishments = parsed.punishments
            rewards = parsed.rewards
            reasoning = parsed.reasoning or ""
            self.punishment_reasoning = reasoning

            # Deanonymize the reasoning for logging purposes
            self.deanonymized_punishment_reasoning = self.deanonymize_reasoning(reasoning)

            if truncated:
                parse_status = "Failed: truncated"
            elif reasoning == "":
                parse_status = "Failed: Empty Reasoning, here raw JSON: " + json_str
            else:
                parse_status = "worked"

            # Helper function to clean keys by removing extra quotes and turning to int
            def clean_agent_key(key):
                key = str(key).strip()
                if key.startswith('"') and key.endswith('"'):
                    key = key[1:-1]
                match = re.search(r"\d+", key)
                if match:
                    return match.group(0)
                return key

            punishment_allocations = {}
            reward_allocations = {}
            tokens_remaining = parameters.ENDOWMENT_STAGE_2

            # Get the number of valid agents (indices)
            num_agents = len(group_state['members'])

            # Map from anonymized numbers to agent instances
            anonymized_number_to_agent = {}
            for i, agent in enumerate(group_state['members']):
                anonymized_number = i + 1
                anonymized_number_to_agent[str(anonymized_number)] = agent

            # Process punishments
            for agent_num_str, tokens in punishments.items():
                clean_key = clean_agent_key(agent_num_str)
                try:
                    agent_num = int(clean_key)
                except ValueError:
                    # Skip invalid keys that cannot be converted to an integer.
                    continue
                if 1 <= agent_num <= num_agents:
                    tokens = int(tokens)
                    tokens = max(0, min(tokens, tokens_remaining))
                    # Map back to the corresponding agent's ID.
                    agent_id = anonymized_number_to_agent[str(agent_num)].agent_id
                    punishment_allocations[agent_id] = tokens
                    tokens_remaining -= tokens
                    if tokens_remaining <= 0:
                        break

            # Process rewards similarly.
            for agent_num_str, tokens in rewards.items():
                clean_key = clean_agent_key(agent_num_str)
                try:
                    agent_num = int(clean_key)
                except ValueError:
                    continue
                if 1 <= agent_num <= num_agents:
                    tokens = int(tokens)
                    tokens = max(0, min(tokens, tokens_remaining))
                    agent_id = anonymized_number_to_agent[str(agent_num)].agent_id
                    reward_allocations[agent_id] = tokens
                    tokens_remaining -= tokens
                    if tokens_remaining <= 0:
                        break
            return punishment_allocations, reward_allocations, parse_status
        except ValidationError as e:
            # Pydantic validation failed
            print(f"Pydantic ValidationError: {e}")
            print("---- JSON CANDIDATE START ----")
            print(json_str)
            print("---- JSON CANDIDATE END ----")
            self.punishment_reasoning = ""
            self.deanonymized_punishment_reasoning = ""
            return {}, {}, "Failed: Pydantic ValidationError"
        except json.JSONDecodeError as e:
            print(f"JSONDecodeError: {e}")
            print("---- JSON CANDIDATE START ----")
            print(json_str)   # or json_str[:1000]
            print("---- JSON CANDIDATE END ----")
            self.punishment_reasoning = ''
            self.deanonymized_punishment_reasoning = ''
            return {}, {}, "Failed: JSONDecodeError"
        except Exception as e:
            print(f"Error parsing punishment response: {type(e).__name__}: {e}")
            # In case of parsing error, reset reasoning and return empty allocations.
            print(f"---- print for debug {self.agent_id}----")
            print(json_str)
            self.punishment_reasoning = ''
            self.deanonymized_punishment_reasoning = ''
            return {}, {}, f"Failed: Parsing Error {type(e).__name__}: {e}"


    def deanonymize_reasoning(self, reasoning):
        """
        Replace anonymized agent numbers in the reasoning with actual agent IDs.
        """
        if not self.anonymized_id_mapping:
            return reasoning  # No mapping available, return original reasoning

        # Prepare a mapping from anonymized agent names to actual names
        # For example, map "Agent 1" to "Agent_ID_0"
        replacement_dict = {f"Agent {k}": f"Agent_ID_{v}" for k, v in self.anonymized_id_mapping.items()}

        # Use an LLM to rewrite the reasoning with replacements
        deanonymized_reasoning = self.rewrite_reasoning_with_replacements(reasoning, replacement_dict)

        return deanonymized_reasoning

    def rewrite_reasoning_with_replacements(self, reasoning, replacement_dict):
        """
        Use an LLM to rewrite the reasoning, replacing anonymized agent names
        with actual agent IDs.
        This method should not expose agent reasoning to the LLM used in the simulation,
        to avoid influencing agent behavior.
        """

        # Construct a prompt for the isolated LLM
        mapping_str = "\n".join([f"'{k}': '{v}'" for k, v in replacement_dict.items()])
        prompt = f"""
The following text refers to agents using anonymized identifiers (e.g., 'Agent 1', 'Agent 2'). Please replace the anonymized agent names with their corresponding actual agent IDs as per the mapping provided, without altering any other content.

Mapping:

{mapping_str}

Text:

{reasoning}

Rewritten Text:
"""

        # Use the summary_api_client for the isolated request
        response = self.summary_api_client.send_request(
            model_name=self.summary_api_client.deployment_name,
            prompt=prompt
        )

        # Extract the rewritten text from the response
        rewritten_text = response.strip()

        return rewritten_text

    def get_past_actions_string(self):
        """
        Helper method to format past actions for prompts.

        Returns:
        str: A formatted string of past actions and outcomes.
        """
        actions = []
        for entry in self.history[-parameters.DISPLAY_PAST_ACTIONS:]:
            round_num = entry.get('round_number', '')
            institution = entry.get('institution_choice', '')
            institution_reasoning = entry.get('institution_reasoning', '')
            contribution = entry.get('contribution', '')
            contribution_reasoning = entry.get('contribution_reasoning', '')
            stage1_payoff = entry.get('stage1_payoff', '')
            stage2_payoff = entry.get('stage2_payoff', '')
            total_round_payoff = entry.get('payoff', '')
            received_punishments = entry.get('received_punishments', 0)
            received_rewards = entry.get('received_rewards', 0)
            assigned_punishments = entry.get('assigned_punishments', 0)
            assigned_rewards = entry.get('assigned_rewards', 0)
            punishment_reasoning = entry.get('punishment_reasoning', '')
            reflection_reasoning = entry.get('reflection_reasoning', '')
            short_reasoning = entry.get('short_reasoning', '')
            rank = entry.get('rank', '')


            # Calculate number of punishment and reward tokens received
            punishment_effect = parameters.PUNISHMENT_EFFECT
            reward_effect = parameters.REWARD_EFFECT

            punishment_tokens_received = int(received_punishments / punishment_effect) if received_punishments > 0 else 0
            reward_tokens_received = int(received_rewards / reward_effect) if received_rewards > 0 else 0

            # Build the action string
            action_str = (
                f"Round {round_num}: Institution: {institution}, "
                f"institution_reasoning: '{institution_reasoning}', "
                f"Contribution: {contribution}, contribution_reasoning: '{contribution_reasoning}', "
                f"Stage 1 Payoff: {stage1_payoff}, Stage 2 Payoff: {stage2_payoff}, Total Round Payoff: {total_round_payoff}, "
                f"Received {punishment_tokens_received} punishment token(s) (total effect: -{received_punishments} tokens), "
                f"Received {reward_tokens_received} reward token(s) (total effect: +{received_rewards} tokens), "
                f"Assigned Punishments: {assigned_punishments}, Assigned Rewards: {assigned_rewards}, "
                f"Punishment Reasoning: '{punishment_reasoning}', "
                f"Reflection Reasoning: '{reflection_reasoning}', "
                f"Short Reasoning: '{short_reasoning}', "
                f"Rank: {rank}"
            )
            actions.append(action_str)

        if actions:
            action_str = "\n".join(actions)
        else:
            action_str = "No past actions."
        return action_str

    def update_payoff(self, amount):
        """
        Update the agent's payoffs.
        Args:
        amount (float): The total payoff for the current round.
        """
        self.round_payoff = amount  # Current round's payoff
        self.cumulative_payoff += amount  # Aggregate cumulative payoff

    def update_history(self, round_data):
        """
        Record the actions and outcomes of the round.
        Args:
        round_data (dict): Contains information about the round.
        """
        self.history.append(round_data)

    def reset_for_new_round(self):
        """
        Reset variables that are specific to a round.
        """
        # Move current round data to anonymous data history before resetting
        if hasattr(self, 'current_round_anonymous_data') and self.current_round_anonymous_data is not None:
            round_data = {
                'round_number': self.round_number,
                'anonymous_data': self.current_round_anonymous_data
            }
            self.anonymous_data_history.append(round_data)
            # Ensure the history does not exceed DISPLAY_PAST_ACTIONS
            if len(self.anonymous_data_history) > parameters.DISPLAY_PAST_ACTIONS:
                self.anonymous_data_history.pop(0)
            self.current_round_anonymous_data = None

        # Reset other attributes
        self.contribution = 0
        self.received_punishments = 0
        self.received_rewards = 0
        #print("RESET assigned_punishments:", self.agent_id, self.assigned_punishments) #debug
        self.assigned_punishments = {}
        self.assigned_rewards = {}
        self.parse_status = ''
        self.current_group = None
        self.round_payoff = 0  # Reset current round's payoff

        # Reset reasoning attributes
        self.institution_reasoning = ''
        self.contribution_reasoning = ''
        self.punishment_reasoning = ''
        self.deanonymized_punishment_reasoning = ''
        self.reflection_reasoning = ''
        self.short_reasoning = ''
        self.reflection_parse_status = ''
        self.anonymized_id_mapping = {}

    def receive_punishment(self, amount):
        """
        Record the amount of punishment received.
        Args:
        amount (float): The total punishment effect received.
        """
        self.received_punishments += amount

    def receive_reward(self, amount):
        """
        Record the amount of reward received.
        Args:
        amount (float): The total reward effect received.
        """
        self.received_rewards += amount

    def get_stage1_payoff(self, group_size, total_group_contribution):
        """
        Calculate the payoff from Stage 1.
        Args:
        group_size (int): The number of members in the group.
        total_group_contribution (float): The sum of contributions in the group.
        Returns:
        float: The payoff from Stage 1.
        """
        # Tokens kept by agent
        tokens_kept = parameters.ENDOWMENT_STAGE_1 - self.contribution
        # Earnings from the public good
        if group_size > 0:
            earnings_from_public_good = (parameters.PUBLIC_GOOD_MULTIPLIER * total_group_contribution) / group_size
        else:
            earnings_from_public_good = 0
        stage1_payoff = tokens_kept + earnings_from_public_good
        return stage1_payoff

    def get_stage2_payoff(self):
        """
        Calculate the net payoff from Stage 2, after considering assigned punishments and rewards.
        Returns:
        float: The payoff from Stage 2.
        """
        #Add randomness
        #randomness = 1.0 +random.uniform(-parameters.RANDOMNESS_RANGE_PAYOFF, parameters.RANDOMNESS_RANGE_PAYOFF)

        # Tokens used for assigning punishments and rewards
        tokens_spent = (
            sum(self.assigned_punishments.values()) * parameters.PUNISHMENT_COST +
            sum(self.assigned_rewards.values()) * parameters.REWARD_COST
        )
        # Tokens remaining from the initial Stage 2 endowment
        tokens_remaining = parameters.ENDOWMENT_STAGE_2 - tokens_spent

        # Effects of punishments and rewards received
        punishment_effect = self.received_punishments  # Already includes the punishment effect
        reward_effect = self.received_rewards  # Already includes the reward effect

        # Net payoff
        #stage2_payoff = (tokens_remaining + reward_effect - punishment_effect) * randomness
        stage2_payoff = tokens_remaining + reward_effect - punishment_effect
        return stage2_payoff

    def __repr__(self):
        return f"Agent({self.agent_id}, Cumulative Payoff: {self.cumulative_payoff})"
