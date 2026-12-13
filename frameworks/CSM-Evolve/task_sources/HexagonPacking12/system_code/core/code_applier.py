# Applies generated code within the CSM-Evolve task runner.
import logging
import re
from typing import Optional, List, Tuple, Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CodeApplier:
    def __init__(self):
        self.char_replacements = {
            '\uff1a': ':', '\uff0c': ',', '\uff1b': ';',
            '\uff08': '(', '\uff09': ')', '\u3010': '[', '\u3011': ']',
            '\u300c': '[', '\u300d': ']', '\uff5b': '{', '\uff5d': '}'
        }
        self.block_patterns = [
            r"# EVOLVE-BLOCK-START\n(.*?)\n# EVOLVE-BLOCK-END",
            r"```python\n(.*?)\n```",
            r"```\n(.*?)\n```"
        ]

    def _clean_think_blocks(self, text: str) -> str:
        think_patterns = [
            r'(?:Thought|\u601d\u8003)[:\uff1a].*?(?=\n\n|\n#|\ndef|\n```|\n$)',
            r'(?:Analysis|\u5206\u6790)[:\uff1a].*?(?=\n\n|\n#|\ndef|\n```|\n$)',
            r'(?:First|\u9996\u5148)[,\uff0c].*?(?=\n\n|\n#|\ndef|\n```|\n$)',
            r'(?:Let me|\u8ba9\u6211).*?(?=\n\n|\n#|\ndef|\n```|\n$)',
            r'(?:Steps|\u6b65\u9aa4)[:\uff1a].*?(?=\n\n|\n#|\ndef|\n```|\n$)',
            r'(?:Approach|\u601d\u8def)[:\uff1a].*?(?=\n\n|\n#|\ndef|\n```|\n$)'
        ]
        cleaned_text = text
        for pattern in think_patterns:
            cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.DOTALL)
        return cleaned_text.strip()

    def _clean_chinese_chars(self, code: str) -> str:
        cleaned = code
        for cn_char, en_char in self.char_replacements.items():
            cleaned = cleaned.replace(cn_char, en_char)
        return cleaned

    def _extract_complete_solver(self, text: str) -> Optional[str]:
        cleaned_text = self._clean_duplicate_markers(text)
        patterns = [
            r'(def run_packing\s*\(.*?\):.*?)(?=\n\s*def\s|\n\s*class\s|\n\s*@|\n\s*# EVOLVE-BLOCK|\n\s*```|\Z)',
            r'(def run_packing\s*\(.*?\):\s*.*?)(?=\n\s*def\s|\n\s*class\s|\n\s*@|\n\s*# EVOLVE-BLOCK|\n\s*```|\Z)'
        ]
        for pattern in patterns:
            matches = re.findall(pattern, cleaned_text, re.DOTALL | re.MULTILINE)
            if matches:
                func_code = matches[-1].strip()
                if ('def run_packing' in func_code and 'return' in func_code and
                        self._validate_indentation(func_code)):
                    return self._clean_chinese_chars(func_code)
        return None

    def extract_code_from_json_response(self, llm_response: str) -> Optional[str]:
        try:
            import json
            cleaned_response = self._clean_json_response(llm_response)
            try:
                response_data = json.loads(cleaned_response)
            except json.JSONDecodeError:
                json_match = re.search(r'\{.*\}', cleaned_response, re.DOTALL)
                if json_match:
                    response_data = json.loads(json_match.group(0))
                else:
                    return None
            return self._extract_code_from_phase2_structure(response_data)
        except Exception as e:
            logger.warning(f"Failed to extract code from JSON response: {e}")
            return None

    def _extract_code_from_phase2_structure(self, data: Dict) -> Optional[str]:
        try:
            crossover_algo = data.get('crossover_algorithm', {})
            if crossover_algo:
                code = crossover_algo.get('code', '')
                if code and self._validate_extracted_code(code):
                    return code
            mutation_algo = data.get('mutation_algorithm', {})
            if mutation_algo:
                code = mutation_algo.get('code', '')
                if code and self._validate_extracted_code(code):
                    return code
            direct_code = data.get('code', '')
            if direct_code and self._validate_extracted_code(direct_code):
                return direct_code
            return None
        except Exception as e:
            logger.warning(f"Failed to extract code from the phase-two JSON response: {e}")
            return None

    def _clean_json_response(self, text: str) -> str:
        cleaned = re.sub(r'```json\s*', '', text)
        cleaned = re.sub(r'\s*```', '', cleaned)
        cleaned = self._clean_think_blocks(cleaned)
        return cleaned.strip()

    def _validate_extracted_code(self, code: str) -> bool:
        if not code or not code.strip():
            return False
        return 'def run_packing' in code and 'return' in code

    def _clean_duplicate_markers(self, text: str) -> str:
        text = re.sub(r'",\s*# EVOLVE-BLOCK-END', '', text)
        text = re.sub(r'"\s*# EVOLVE-BLOCK-END', '', text)
        if text.count('# EVOLVE-BLOCK-END') > 1:
            parts = text.split('# EVOLVE-BLOCK-END', 1)
            text = parts[0] + '# EVOLVE-BLOCK-END'
        return text

    def _validate_indentation(self, code: str) -> bool:
        lines = code.split('\n')
        non_empty_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith('#'):
                non_empty_lines.append(line)
        if len(non_empty_lines) <= 1:
            return True
        indent_levels = set()
        for line in non_empty_lines[1:]:
            leading_spaces = len(line) - len(line.lstrip(' '))
            if leading_spaces > 0:
                indent_levels.add(leading_spaces)
        if indent_levels:
            common_indents = {2, 4, 8}
            has_common_indent = any(indent in common_indents for indent in indent_levels)
            if not has_common_indent and len(indent_levels) > 1:
                logger.warning(f"Inconsistent code indentation: {indent_levels}")
                return True
        return True

    def _parse_diff_blocks(self, diff_text: str) -> Optional[List[Tuple[str, str]]]:
        diff_blocks = []
        standard_pattern = r'<<<<<<<\s*(SEARCH|OLD|\u65e7\u4ee3\u7801)\s*\n(.*?)\n=======\s*(REPLACE|NEW|\u65b0\u4ee3\u7801)\s*\n(.*?)\n>>>>>>>\s*(REPLACE|NEW|\u65b0\u4ee3\u7801)\s*'
        matches = re.findall(standard_pattern, diff_text, re.DOTALL | re.IGNORECASE)
        if matches:
            for _, search, _, replace, _ in matches:
                diff_blocks.append((
                    self._clean_chinese_chars(search.strip()),
                    self._clean_chinese_chars(replace.strip())
                ))
            return diff_blocks if diff_blocks else None
        simple_patterns = [
            r'(SEARCH|OLD|\u539f\u4ee3\u7801|\u65e7\u4ee3\u7801)[:\uff1a]\n(.*?)\n(REPLACE|NEW|\u65b0\u4ee3\u7801|\u66ff\u6362)[:\uff1a]\n(.*?)(?=\n(SEARCH|OLD|\u539f\u4ee3\u7801|\u65e7\u4ee3\u7801)|$)',
        ]
        for pattern in simple_patterns:
            matches = re.findall(pattern, diff_text, re.DOTALL | re.IGNORECASE)
            if matches:
                for _, search, _, replace, _ in matches:
                    diff_blocks.append((
                        self._clean_chinese_chars(search.strip()),
                        self._clean_chinese_chars(replace.strip())
                    ))
                return diff_blocks if diff_blocks else None
        logger.warning("No valid diff block was parsed; attempting direct function extraction")
        return None

    def _apply_diff_blocks(self, old_code: str, diff_blocks: List[Tuple[str, str]]) -> str:
        old_lines = old_code.splitlines()
        modified = False
        for search_text, replace_text in diff_blocks:
            search_lines = search_text.splitlines()
            replace_lines = replace_text.splitlines()
            start_idx = self._find_code_block(old_lines, search_lines)
            if start_idx == -1:
                start_idx = self._fuzzy_find_code_block(old_lines, search_lines)
                if start_idx == -1:
                    logger.warning(f"No matching code block found: {search_text[:100]}...")
                    continue
            end_idx = start_idx + len(search_lines)
            old_lines = old_lines[:start_idx] + replace_lines + old_lines[end_idx:]
            logger.debug(f"Replaced code block (start line: {start_idx}, length: {len(search_lines)})")
            modified = True
        return "\n".join(old_lines) if modified else old_code

    def _find_code_block(self, code_lines: List[str], search_lines: List[str]) -> int:
        if not search_lines:
            return -1
        search_clean = [line.rstrip() for line in search_lines]
        code_clean = [line.rstrip() for line in code_lines]
        for i in range(len(code_clean) - len(search_clean) + 1):
            match = True
            for j in range(len(search_clean)):
                if search_clean[j].strip() == "" and code_clean[i + j].strip() == "":
                    continue
                if search_clean[j] != code_clean[i + j]:
                    match = False
                    break
            if match:
                return i
        return -1

    def _fuzzy_find_code_block(self, code_lines: List[str], search_lines: List[str], max_diff: int = 2) -> int:
        if not search_lines or len(code_lines) < len(search_lines):
            return -1
        code_clean = [line.rstrip() for line in code_lines]
        search_clean = [line.rstrip() for line in search_lines]
        search_len = len(search_clean)
        for i in range(len(code_clean) - search_len + 1):
            diff_count = 0
            for j in range(search_len):
                if search_clean[j].strip() == "" and code_clean[i + j].strip() == "":
                    continue
                if search_clean[j] != code_clean[i + j]:
                    diff_count += 1
                    if diff_count > max_diff:
                        break
            if diff_count <= max_diff:
                logger.warning(f"Fuzzy matching found a code block (changed lines: {diff_count})")
                return i
        return -1

    def apply_diff(self, old_code: str, llm_response: str) -> str:
        if not llm_response.strip():
            logger.warning("LLM response is empty; retaining the current code")
            return old_code
        cleaned_response = self._clean_think_blocks(llm_response)
        logger.info(f"Cleaned response length: {len(cleaned_response)} (original length: {len(llm_response)})")
        structured_code = self.extract_code_from_structured_response(cleaned_response)
        if structured_code and self._validate_extracted_code(structured_code):
            logger.info("Parsed code from the structured response")
            new_function = self._extract_complete_solver(structured_code)
            if new_function:
                old_function = self._extract_complete_solver(old_code)
                if new_function != old_function:
                    return self._replace_function(old_code, new_function)
        for pattern in self.block_patterns:
            block_match = re.search(pattern, cleaned_response, re.DOTALL)
            if block_match:
                new_block = self._clean_chinese_chars(block_match.group(1).strip())
                if 'def run_packing' in new_block and 'return' in new_block:
                    logger.info(f"Extracted a marked code block ({pattern[:20]}...); checking the diff")
                    block_function = self._extract_complete_solver(new_block)
                    old_function = self._extract_complete_solver(old_code)
                    if block_function and block_function != old_function:
                        if re.search(pattern, old_code, re.DOTALL):
                            return re.sub(
                                pattern,
                                f"# EVOLVE-BLOCK-START\n{new_block}\n# EVOLVE-BLOCK-END",
                                old_code,
                                flags=re.DOTALL
                            )
                        else:
                            return self._replace_function(old_code, block_function)
                    else:
                        logger.warning("The extracted function matches the current function; skipping replacement")
        new_solver = self._extract_complete_solver(cleaned_response)
        if new_solver:
            old_solver = self._extract_complete_solver(old_code)
            if new_solver != old_solver:
                logger.info("Extracted the complete run_packing function and replaced the existing function")
                return self._replace_function(old_code, new_solver)
            else:
                logger.warning("The extracted function matches the current function; skipping replacement")
        diff_blocks = self._parse_diff_blocks(cleaned_response)
        if diff_blocks:
            logger.info(f"Parsed {len(diff_blocks)} diff blocks; applying them to the current code")
            new_code = self._apply_diff_blocks(old_code, diff_blocks)
            if new_code != old_code:
                if 'def run_packing' in new_code and 'return' in new_code:
                    logger.info("Diff block replacement succeeded")
                    return new_code
                else:
                    logger.warning("Code is incomplete after applying the diff; skipping replacement")
        if 'def run_packing' in cleaned_response:
            logger.warning("All standard methods failed; attempting to extract the first function")
            first_function_match = re.search(r'(def run_packing\s*\(.*?\):.*?return.*?)(?=\n\s*def|\n\s*class|\Z)',
                                             cleaned_response, re.DOTALL)
            if first_function_match:
                forced_function = first_function_match.group(1).strip()
                forced_function = self._clean_chinese_chars(forced_function)
                if 'def run_packing' in forced_function and 'return' in forced_function:
                    logger.info("Forced function extraction succeeded; applying replacement")
                    return self._replace_function(old_code, forced_function)
        logger.error("All replacement methods failed; retaining the current code")
        logger.debug(f"First 500 characters of the raw response: {llm_response[:500]}")
        return old_code

    def extract_code_from_structured_response(self, llm_response: str) -> Optional[str]:
        try:
            crossover_section = self._extract_structured_section(llm_response, "Crossover-line algorithm")
            if crossover_section:
                crossover_code = self._extract_code_from_section(crossover_section)
                if crossover_code and self._validate_extracted_code(crossover_code):
                    return crossover_code
            mutation_section = self._extract_structured_section(llm_response, "Mutation-line algorithm")
            if mutation_section:
                mutation_code = self._extract_code_from_section(mutation_section)
                if mutation_code and self._validate_extracted_code(mutation_code):
                    return mutation_code
            greedy_section = self._extract_structured_section(llm_response, "Greedy-line algorithm")
            if greedy_section:
                greedy_code = self._extract_code_from_section(greedy_section)
                if greedy_code and self._validate_extracted_code(greedy_code):
                    return greedy_code
            return None
        except Exception as e:
            logger.warning(f"Failed to extract code from the structured response: {e}")
            return None

    def _extract_structured_section(self, text: str, section_name: str) -> str:
        try:
            pattern = rf"=== {section_name} ===(.*?)(?=== |$)"
            match = re.search(pattern, text, re.DOTALL)
            return match.group(1).strip() if match else ""
        except Exception as e:
            return ""

    def _extract_code_from_section(self, section_text: str) -> str:
        try:
            block_match = re.search(
                r"#\s*EVOLVE-BLOCK-START\s*(.*?)\s*#\s*EVOLVE-BLOCK-END",
                section_text,
                re.DOTALL | re.IGNORECASE,
            )
            if block_match:
                return block_match.group(1).strip()
            code_start = section_text.find("Code implementation:")
            if code_start != -1:
                code_part = section_text[code_start + len("Code implementation:"):].strip()
                func_match = re.search(r"def run_packing\(.*?\):.*?return.*?(?=\n\s*$|\n\s*def|\Z)", code_part, re.DOTALL)
                if func_match:
                    return func_match.group(0).strip()
            return ""
        except Exception as e:
            return ""

    def _replace_function(self, old_code: str, new_function: str) -> str:
        logger.info(f"Replacing function; new function length: {len(new_function)}")
        patterns = [
            r'(def run_packing\s*\(.*?\):.*?)(?=\n\s*def\s|\n\s*class\s|\n\s*@|\n\s*# EVOLVE-BLOCK|\Z)',
            r'# EVOLVE-BLOCK-START\n.*?\n# EVOLVE-BLOCK-END'
        ]
        for pattern in patterns:
            if re.search(pattern, old_code, re.DOTALL):
                result = re.sub(pattern, new_function, old_code, flags=re.DOTALL)
                if result != old_code:
                    return result
        if 'def run_packing' not in old_code:
            logger.warning("No run_packing function exists in the current code; appending the new function")
            lines = [line for line in old_code.split('\n') if line.strip() and not line.strip().startswith('#')]
            if lines:
                return '\n'.join(lines) + '\n\n' + new_function
            else:
                return new_function
        logger.warning("No existing function definition was found; appending the new function")
        return f"{old_code}\n\n{new_function}"

    def apply_complete_code(self, old_code: str, new_complete_code: str, algorithm_info: Dict) -> str:
        logger.info(f"🔄 Applying complete code: {algorithm_info.get('name', 'unknown')}")
        if not new_complete_code or not new_complete_code.strip():
            logger.error("❌ New code is empty; retaining the current code")
            return old_code
        if not self._validate_complete_code(new_complete_code):
            logger.error("❌ Code integrity validation failed")
            return old_code
        cleaned_code = self._clean_and_standardize_code(new_complete_code)
        if '# EVOLVE-BLOCK-START' not in cleaned_code:
            cleaned_code = f"# EVOLVE-BLOCK-START\n{cleaned_code}\n# EVOLVE-BLOCK-END"
        logger.info(f"✅ Complete code processing finished: {len(cleaned_code)} characters")
        return cleaned_code

    def _validate_complete_code(self, code: str) -> bool:
        if not code or len(code.strip()) < 50:
            return False
        if 'def run_packing' not in code or 'return' not in code:
            return False
        try:
            compile(code, '<string>', 'exec')
            return True
        except SyntaxError as e:
            logger.error(f"❌ Code syntax error: {e}")
            try:
                fixed_code = self._auto_fix_indentation(code)
                compile(fixed_code, '<string>', 'exec')
                return True
            except:
                return False

    def _auto_fix_indentation(self, code: str) -> str:
        lines = code.split('\n')
        fixed_lines = []
        for line in lines:
            if line.strip().startswith(('if ', 'for ', 'while ', 'def ', 'else:', 'elif ')):
                fixed_lines.append('    ' + line.lstrip())
            else:
                fixed_lines.append(line)
        return '\n'.join(fixed_lines)

    def _clean_and_standardize_code(self, code: str) -> str:
        cleaned = self._clean_chinese_chars(code)
        cleaned = self._fix_encoding_issues(cleaned)
        cleaned = self._normalize_indentation(cleaned)
        cleaned = self._remove_excessive_blank_lines(cleaned)
        return cleaned

    def _normalize_indentation(self, code: str) -> str:
        lines = code.split('\n')
        normalized_lines = []
        for line in lines:
            line = line.replace('\t', '    ')
            normalized_lines.append(line)
        return '\n'.join(normalized_lines)

    def _remove_excessive_blank_lines(self, code: str) -> str:
        lines = code.split('\n')
        cleaned_lines = []
        blank_line_count = 0
        for line in lines:
            if line.strip() == '':
                blank_line_count += 1
                if blank_line_count <= 2:
                    cleaned_lines.append(line)
            else:
                blank_line_count = 0
                cleaned_lines.append(line)
        return '\n'.join(cleaned_lines)

    def _fix_encoding_issues(self, text: str) -> str:
        if not text:
            return text
        replacements = {
            '\\"': '"',
            '\\n': '\n',
            '\\t': '\t',
            '\\r': '\r',
            '\\\\': '\\',
            '\\u0027': "'",
            '\\u0022': '"',
            '\\/': '/'
        }
        cleaned = text
        for escaped, actual in replacements.items():
            cleaned = cleaned.replace(escaped, actual)
        return cleaned
