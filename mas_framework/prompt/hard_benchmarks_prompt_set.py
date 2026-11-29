from typing import Dict, Any
from mas_framework.prompt.prompt_set import PromptSet
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from mas_framework.prompt.gsm8k_prompt_set import ROLE_DESCRIPTION


@PromptSetRegistry.register("math_hard")
class MathHardPromptSet(PromptSet):
    @staticmethod
    def get_role():
        return "Math Solver"

    @staticmethod
    def get_constraint(role):
        base = ROLE_DESCRIPTION.get(role, "You are an expert mathematician.")
        return (
            f"{base}\n"
            "Solve the competition math problem carefully step by step. "
            "Keep exact symbolic/LaTeX forms (fractions, radicals, pi, intervals, coordinates) "
            "instead of rounding to decimals unless asked. "
            "Always put your final answer inside \\boxed{}."
        )

    @staticmethod
    def get_description(role):
        return MathHardPromptSet.get_constraint(role)

    @staticmethod
    def get_role_connection():
        roles = list(ROLE_DESCRIPTION.keys())
        return [(a, b) for a in roles for b in roles]

    @staticmethod
    def get_format():
        return "Put the final exact mathematical answer inside \\boxed{}."

    @staticmethod
    def get_answer_prompt(question, role="Math Solver"):
        return f"Problem:\n{question}\n\nProvide a rigorous step-by-step solution and conclude with your final answer inside \\boxed{{}}.\n"

    @staticmethod
    def get_decision_constraint():
        return (
            "You are given a math problem and solutions from multiple agents. "
            "Carefully verify their derivations, resolve any discrepancies, and determine the most reliable exact answer. "
            "Keep exact LaTeX/symbolic notation (e.g., \\frac{13}{18}, 18+2\\pi, (2,\\infty)) rather than approximating decimals. "
            "End your response with the final answer inside \\boxed{}."
        )

    @staticmethod
    def get_decision_role():
        return "You are the chief mathematical referee synthesizing solutions from multiple experts."

    @staticmethod
    def get_decision_few_shot():
        return ""

    @staticmethod
    def get_query_prompt(question):
        return question

    @staticmethod
    def get_file_analysis_prompt(query, file):
        return f"{query}\n{file}"

    @staticmethod
    def get_websearch_prompt(question, query):
        return f"{question}\n{query}"

    @staticmethod
    def get_adversarial_answer_prompt(question):
        return question

    @staticmethod
    def get_distill_websearch_prompt(question, query, results):
        return f"{question}\n{results}"

    @staticmethod
    def get_reflect_prompt(question, answer):
        return f"{question}\n{answer}"

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return "\n".join(str(v) for v in materials.values())

    @staticmethod
    def get_react_prompt(question, solution, feedback):
        return f"{question}\n{solution}\n{feedback}"


MMLU_PRO_ROLES = {
    "Domain Expert": (
        "You are a domain specialist with deep academic knowledge across STEM, law, economics, and humanities. "
        "Analyze the multiple-choice question rigorously and eliminate distractors."
    ),
    "Logical Reasoner": (
        "You are a formal logic and critical thinking expert. "
        "Verify every premise, check calculations or definitions, and identify subtle traps in the options."
    ),
    "Fact Checker": (
        "You are a meticulous reviewer who cross-checks claims from other agents against established principles. "
        "Point out errors in other agents' reasoning if any exist."
    ),
    "Quantitative Analyst": (
        "You are a quantitative problem solver skilled in formulas, units, and step-by-step derivations. "
        "Double-check numerical or symbolic steps before selecting an option."
    ),
}


@PromptSetRegistry.register("mmlu_pro")
class MMLUProPromptSet(PromptSet):
    @staticmethod
    def get_role():
        return "Domain Expert"

    @staticmethod
    def get_constraint(role):
        base = MMLU_PRO_ROLES.get(role, MMLU_PRO_ROLES["Domain Expert"])
        return (
            f"{base}\n"
            "This is a 10-option multiple-choice question (options A through J). "
            "Reason step by step and conclude with the exact format: The answer is <LETTER>."
        )

    @staticmethod
    def get_description(role):
        return MathHardPromptSet.get_constraint(role)

    @staticmethod
    def get_role_connection():
        roles = list(ROLE_DESCRIPTION.keys())
        return [(a, b) for a in roles for b in roles]

    @staticmethod
    def get_description(role):
        return MMLUProPromptSet.get_constraint(role)

    @staticmethod
    def get_role_connection():
        roles = list(MMLU_PRO_ROLES.keys())
        return [(a, b) for a in roles for b in roles]

    @staticmethod
    def get_format():
        return "The answer is <LETTER> (a single uppercase letter from A to J)."

    @staticmethod
    def get_answer_prompt(question, role="Domain Expert"):
        return f"{question}\n\nAnalyze carefully and end your response with: The answer is <LETTER>.\n"

    @staticmethod
    def get_decision_constraint():
        return (
            "You are given a 10-option multiple-choice question (A to J) and analyses from multiple agents. "
            "Synthesize their reasoning, verify the most sound argument, and output the final choice. "
            "The last line of your output MUST strictly follow the format: The answer is <LETTER> (where <LETTER> is a single uppercase letter A-J)."
        )

    @staticmethod
    def get_decision_role():
        return "You are the final adjudicator synthesizing expert opinions for a 10-option multiple-choice exam."

    @staticmethod
    def get_decision_few_shot():
        return ""

    @staticmethod
    def get_query_prompt(question):
        return question

    @staticmethod
    def get_file_analysis_prompt(query, file):
        return f"{query}\n{file}"

    @staticmethod
    def get_websearch_prompt(question, query):
        return f"{question}\n{query}"

    @staticmethod
    def get_adversarial_answer_prompt(question):
        return question

    @staticmethod
    def get_distill_websearch_prompt(question, query, results):
        return f"{question}\n{results}"

    @staticmethod
    def get_reflect_prompt(question, answer):
        return f"{question}\n{answer}"

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return "\n".join(str(v) for v in materials.values())

    @staticmethod
    def get_react_prompt(question, solution, feedback):
        return f"{question}\n{solution}\n{feedback}"
