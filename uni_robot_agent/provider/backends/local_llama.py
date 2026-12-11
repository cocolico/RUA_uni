"""Local multimodal llama-server using the shared Responses-to-Chat codec."""

from uni_robot_agent.provider.conversions import responses_chat
from uni_robot_agent.provider.conversions.tool_images import tool_images_as_user_content
from uni_robot_agent.provider.image_encoding import encode_chat_images


class LocalLlamaAdapter:
    profile_name = "local_llama.chat_completions"
    target_url = staticmethod(responses_chat.target_url)
    decode_response = staticmethod(responses_chat.decode_response)

    def encode_request(self, request):
        result = responses_chat.encode_request(request)
        body = result.body
        body["messages"] = tool_images_as_user_content(body["messages"])
        encode_chat_images(body["messages"])
        body["stream"] = False
        body["parallel_tool_calls"] = False
        body["chat_template_kwargs"] = {"enable_thinking": False}
        if request.get("max_output_tokens"):
            body["max_tokens"] = request["max_output_tokens"]
        return result
