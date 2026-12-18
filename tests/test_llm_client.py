import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from llm_client import diagnose_api, generate_response


class FakeResponse:
    def __init__(self, payload: object, status: int = 200) -> None:
        self.payload = json.dumps(payload).encode("utf-8")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self) -> bytes:
        return self.payload

    def getcode(self) -> int:
        return self.status


class LlmClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "test-secret-key",
                "LLM_BASE_URL": "https://api.groq.com/openai/v1/",
                "LLM_MODEL": "openai/gpt-oss-20b",
            },
        )
        self.environment.start()
        self.dotenv = patch("llm_client.load_dotenv")
        self.dotenv.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(self.dotenv.stop)

    def test_success_posts_to_single_chat_completions_path(self) -> None:
        response_body = {"choices": [{"message": {"content": "Hello"}}]}
        with patch("llm_client.urllib.request.urlopen", return_value=FakeResponse(response_body)) as urlopen:
            answer, error = generate_response("Hello?", [{"content": "Relevant fact"}])

        request = urlopen.call_args.args[0]
        self.assertEqual(answer, "Hello")
        self.assertIsNone(error)
        self.assertEqual(request.full_url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret-key")
        self.assertIn("Relevant fact", json.loads(request.data)["messages"][0]["content"])

    def test_cloudflare_1010_is_reported_as_intermediary_block_without_secrets(self) -> None:
        error = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            403,
            "Forbidden",
            {"Server": "cloudflare", "CF-Ray": "test-ray"},
            io.BytesIO(b"error code: 1010"),
        )
        with patch("llm_client.urllib.request.urlopen", side_effect=error):
            _, message = generate_response("Hello?", [])

        self.assertIn("intermediary/CDN", message)
        self.assertIn("1010", message)
        self.assertNotIn("test-secret-key", message)

    def test_status_errors_are_actionable_and_do_not_include_api_body(self) -> None:
        cases = {
            401: "rejected authentication",
            403: "Access was denied",
            404: "endpoint or model was not found",
            429: "rate or quota limit",
            503: "server error",
        }
        for status, expected in cases.items():
            with self.subTest(status=status):
                error = urllib.error.HTTPError(
                    "https://api.groq.com/openai/v1/chat/completions",
                    status,
                    "Request failed",
                    {},
                    io.BytesIO(b"private response content"),
                )
                with patch("llm_client.urllib.request.urlopen", side_effect=error):
                    _, message = generate_response("Hello?", [])
                self.assertIn(f"HTTP {status}", message)
                self.assertIn(expected, message)
                self.assertNotIn("private response content", message)
                self.assertNotIn("test-secret-key", message)

    def test_invalid_json_empty_answer_and_timeout_fall_back_safely(self) -> None:
        invalid_json = FakeResponse({})
        invalid_json.payload = b"{invalid-json"
        cases = [
            (invalid_json, "invalid JSON"),
            (FakeResponse({"choices": [{"message": {"content": " "}}]}), "empty or unexpected answer"),
            (TimeoutError(), "Network error or timeout"),
        ]
        for response, expected in cases:
            with self.subTest(expected=expected):
                side_effect = response if isinstance(response, Exception) else None
                with patch(
                    "llm_client.urllib.request.urlopen",
                    side_effect=side_effect,
                    return_value=None if side_effect else response,
                ):
                    answer, message = generate_response("Hello?", [])
                self.assertTrue(answer)
                self.assertIn(expected, message)

    def test_diagnostics_check_models_and_minimal_chat_without_real_network(self) -> None:
        responses = [
            FakeResponse({"data": []}),
            FakeResponse({"choices": [{"message": {"content": "OK"}}]}),
        ]
        with patch("llm_client.urllib.request.urlopen", side_effect=responses) as urlopen:
            results = diagnose_api()

        self.assertTrue(all(result["ok"] for result in results))
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(urlopen.call_args_list[0].args[0].full_url, "https://api.groq.com/openai/v1/models")
        chat_request = urlopen.call_args_list[1].args[0]
        self.assertEqual(chat_request.full_url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(json.loads(chat_request.data)["model"], "openai/gpt-oss-20b")
        self.assertNotIn("test-secret-key", repr(results))

    def test_local_only_never_sends_api_request(self) -> None:
        with patch("llm_client.urllib.request.urlopen") as urlopen:
            answer, error = generate_response("Hello?", [], local_only=True)
        self.assertTrue(answer)
        self.assertIsNone(error)
        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()