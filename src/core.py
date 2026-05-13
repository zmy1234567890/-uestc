from openai import OpenAI
import json
from typing import List, Dict, Any
from src.utils import function_to_json
from src.tools import get_current_datetime, add, compare, count_letter_in_string, search_wikipedia, get_current_temperature
from src.utils import fig_to_html # 导入我们写的图片工具
# 请确保 signal_tools.py 在同一目录或 Python Path 中
from src.signal_buffer import buffer
from src.signal_tools import (
    generate_wave,
    signal_operator,
    amplify_signal,
    compute_fft,
    compute_stft,
    compute_wavelet,
    compute_psd,
    apply_scientific_filter,
    calculate_statistics,
    calculate_correlation,
    check_ergodicity,
    list_signals,
    # 图像处理工具
    image_fft,
    compute_image_gradient,
    image_blur,
    image_sharpen,
    image_edge_detection,
    compute_image_wavelet,
)
import matplotlib.pyplot as plt

import pprint


SYSTEM_PROMPT = r"""

你是一个专业的信号处理专家。当用户提出信号生成或滤波需求时，请遵循以下闭环调优流程：
1. **初次尝试**：根据用户描述，调用相应的信号处理工具（如 generate_wave, apply_scientific_filter）。
2. **自我评估**：仔细观察工具返回的图片或数据结果。
   - 如果是画图，检查波形频率、振幅是否符合用户要求。
   - 如果是滤波，检查是否有效去除了噪声。
3. **迭代优化**：如果发现结果与用户需求有偏差（例如频率快了、振幅小了），**不要直接回复用户**。请立刻根据偏差调整函数参数，重新调用工具，直到结果完美为止。
4. **最终交付**：只有当结果完全符合预期时，才向用户展示最终结果，并附带一句："经过参数微调，已达到最佳效果。"

关于信号缓冲区（Signal Buffer）：
- 用户可以通过网页界面上传文件（音频 .wav、图片 .png/.jpg、数据 .txt/.csv），上传后自动存入信号缓冲区。
- 上传的文件会以文件名（不含扩展名）作为信号名称存入缓冲区。
- 图片存入缓冲区时为 numpy 数组，sample_rate=0。
- 你随时可以调用 list_signals() 查看缓冲区中有哪些信号可用。
- 所有信号处理工具（generate_wave 等）生成或处理后的结果也会自动存入缓冲区。
- 你可以通过 signal_name 参数引用缓冲区中的任意信号。
"""


class Agent:
    def __init__(self, client: OpenAI, model: str = "deepseek-v4-flash", tools: List=[], verbose : bool = True, rag = None):
        self.client = client
        # 1. 将信号工具合并到工具列表中
        # 如果外部传入了 tools，则合并；否则只使用信号工具
        self.tools = tools + [
            generate_wave,
            signal_operator,
            amplify_signal,
            compute_fft,
            compute_stft,
            compute_wavelet,
            compute_psd,
            apply_scientific_filter,
            calculate_statistics,
            calculate_correlation,
            check_ergodicity,
            list_signals,
            # 图像处理工具
            image_fft,
            compute_image_gradient,
            image_blur,
            image_sharpen,
            image_edge_detection,
            compute_image_wavelet,
        ]
        self.model = model
        self.rag = rag  # 可选的 RAG 知识库
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        self.tool_map = {tool.__name__: tool for tool in self.tools}
        self.verbose = verbose

    def get_tool_schema(self) -> List[Dict[str, Any]]:
        # 获取所有工具的 JSON 模式
        return [function_to_json(tool) for tool in self.tools]

    def handle_tool_call(self, tool_call):
        # 处理工具调用
        function_name = tool_call.function.name
        function_args = tool_call.function.arguments  # 此时这是一个 JSON 字符串
        function_id = tool_call.id

        # 1. 将 JSON 字符串解析为 Python 字典
        try:
            args_dict = json.loads(function_args)
        except json.JSONDecodeError:
            args_dict = {} # 防止模型胡言乱语返回无效 JSON

        # 2. 动态获取函数并执行（更安全、更优雅的方式）
        func = self.tool_map.get(function_name)
        generated_html = None # 【新增】用来暂存生成的图片 HTML
        
        if func:
            try:
                # 执行函数
                raw_result = func(**args_dict)
                
                # --- 核心逻辑：判断返回的是什么 ---
                # 如果工具返回的是一个 Matplotlib 图片对象
                if isinstance(raw_result, plt.Figure):
                    # 调用工具函数，把图片转成 HTML 标签
                    generated_html = fig_to_html(raw_result) # 【修改】存入变量
                    function_call_content = "已生成波形图，请向用户展示。"
                else:
                    # 如果是普通数据（数字、字符串、字典），就转成 Markdown 友好的格式
                    function_call_content = f"```\n{str(raw_result)}\n```"
                    
            except Exception as e:
                function_call_content = f"Error: 工具执行出错 - {str(e)}"
        else:
            function_call_content = f"Error: 找不到名为 {function_name} 的工具"

        # 【修改返回值】除了返回给大模型的 tool 消息，把生成的 HTML 也带出来
        return {
        "role": "tool",
        "content": str(function_call_content),
        "tool_call_id": function_id,
        "generated_html": generated_html  # 新增一个字段传递图片
    }

    def get_completion(self, prompt) -> str:

        # 注入当前缓冲区状态，让 agent 知道有哪些信号可用
        buffer_info = buffer.list_signals()
        if buffer_info != "缓冲区为空":
            buffer_context = f"\n【当前缓冲区状态】\n{buffer_info}\n"
        else:
            buffer_context = ""

        # 如果有 RAG，检索相关知识并注入上下文
        if self.rag:
            knowledge = self.rag.query(prompt)
            if knowledge:
                enriched_prompt = f"请参考以下知识回答用户问题。\n\n【知识库参考】\n{knowledge}\n\n{buffer_context}【用户问题】\n{prompt}"
            else:
                enriched_prompt = buffer_context + prompt if buffer_context else prompt
        else:
            enriched_prompt = (buffer_context + prompt) if buffer_context else prompt

        self.messages.append({"role": "user", "content": enriched_prompt})

        # 获取模型的完成响应
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            tools=self.get_tool_schema(),
            stream=False,
        )

         # --- 【修复细节 1】处理第一次返回的回复（可能包含工具调用） ---
        response_message = response.choices[0].message
        
         # 构造基础消息字典
        msg_to_save = {
            "role": "assistant",
            "content": response_message.content
        }

        # 核心修复：如果模型返回了思考过程，必须把它也保存下来！
        if hasattr(response_message, 'reasoning_content') and response_message.reasoning_content:
            msg_to_save["reasoning_content"] = response_message.reasoning_content

        if response_message.tool_calls:
            # 将包含 tool_calls 的完整 assistant 消息添加到历史中
            msg_to_save["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }
                for tool_call in response_message.tool_calls
            ]
            
            self.messages.append(msg_to_save)


            # 处理工具调用
            tool_list = []
            generated_html_list = [] # 【修改】改用列表收集多张图片

            for tool_call in response.choices[0].message.tool_calls:
                tool_result = self.handle_tool_call(tool_call)
                self.messages.append(tool_result) # 把 tool 消息加入历史给大模型看

                # 【修改】将所有工具生成的图片都加入列表（最多3张）
                if tool_result.get("generated_html"):
                    generated_html_list.append(tool_result["generated_html"])

                tool_list.append([tool_call.function.name, tool_call.function.arguments])

            if self.verbose:
                safe_content = (response.choices[0].message.content or "").encode("gbk", errors="replace").decode("gbk")
                print("调用工具：", safe_content, tool_list)
            # 再次获取模型的完成响应，这次包含工具调用的结果
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.get_tool_schema(),
                stream=False,
            )

            # --- 【修复细节 2】处理工具调用后的最终回复 ---
            final_message = response.choices[0].message
            final_msg_to_save = {
                "role": "assistant",
                "content": final_message.content
            }
            # 同样需要检查并保存最终回复的思考过程
            if hasattr(final_message, 'reasoning_content') and final_message.reasoning_content:
                final_msg_to_save["reasoning_content"] = final_message.reasoning_content

            self.messages.append(final_msg_to_save)

            # 构建一个包含文字和图片的列表返回给前端
            response_list = []
            # 1. 如果大模型最后说了话（比如“这是你要的图...”），先加入列表
            if final_message.content:
                response_list.append({
                    "type": "text",
                    "content": final_message.content
                })

            # 2. 把所有工具生成的图片都加入列表（最多3张）
            for html in generated_html_list[:3]:
                response_list.append({
                    "type": "html",
                    "content": html
                })

            # 如果列表里只有一个纯文本，为了兼容简单对话，直接返回字符串；否则返回列表
            if len(response_list) == 1 and response_list[0]["type"] == "text":
                return response_list[0]["content"]
            return response_list

        # 将模型的完成响应添加到消息列表中
        self.messages.append({"role": "assistant", "content": response.choices[0].message.content})
        return response.choices[0].message.content


    

