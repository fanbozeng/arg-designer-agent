#!/usr/bin/env python
# -*- coding: utf-8 -*-

import ast
import astunparse
import subprocess
import sys
from typing import List

from mas_framework.tools.coding.executor_utils import function_with_timeout
from mas_framework.tools.coding.executor_types import ExecuteResult, Executor


def get_call_str(assert_statement: str) -> str:
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left # type: ignore
    except:
        call_str = ast_parsed.body[0].test # type: ignore

    return astunparse.unparse(call_str).strip()

def get_output(func: str, assert_statement: str, timeout: int = 5) -> str:
    try:
        exec(f"from typing import *\n{func}", globals())
        func_call = get_call_str(assert_statement)
        output = function_with_timeout(eval, (func_call, globals()), timeout)
        return output
    except TimeoutError:
        return "TIMEOUT"
    except Exception as e:
        return str(e)
    
def execute_code_get_return(code: str):
    local_vars = {}
    try:
        exec(code, {}, local_vars)
        if 'answer' in local_vars:
            return local_vars['answer']
        else:
            return None
    except Exception as e:
        return f"Error occurred: {e}"

class PyExecutor(Executor):
    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:
        # Combine function code and assert statement; run in an isolated killable subprocess
        # so adversarial infinite loops cannot hang the main asyncio event loop.
        imports = 'from typing import *'
        func_test_list = [f'{imports}\n{func}\n{test}' for test in tests]

        success_tests = []
        failed_tests = []
        is_passing = True
        for i, code_str in enumerate(func_test_list):
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", code_str],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if proc.returncode == 0:
                    success_tests.append(tests[i])
                else:
                    err_line = (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "AssertionError")
                    failed_tests.append(f"{tests[i]} # output: {err_line}")
                    is_passing = False
            except subprocess.TimeoutExpired:
                failed_tests.append(f"{tests[i]} # output: TIMEOUT")
                is_passing = False
            except Exception as e:
                failed_tests.append(f"{tests[i]} # output: {e}")
                is_passing = False

        state = [test in success_tests for test in tests]

        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """
        Evaluates the implementation on Human-Eval Python.

        probably should be written in a dataset-agnostic way but not now
        """
        
        code = f"""{func}

{test}

check({name})
    """
        try:
            function_with_timeout(exec, (code, globals()), timeout)
            return True
        except Exception:
            return False
        