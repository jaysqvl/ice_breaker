import json
import os
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
import requests
from xdk import Client
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_openai import ChatOpenAI

OFFLINE_PROVIDER_ENV = {
    "OPENAI_API_KEY": "offline-test",
    "SERPAPI_API_KEY": "offline-test",
    "TWITTER_BEARER_TOKEN": "offline-test",
}

with patch.dict(os.environ, OFFLINE_PROVIDER_ENV):
    from agents import linkedin_lookup_agent, twitter_lookup_agent
    from chains import custom_chains
    import ice_breaker
    from output_parsers import TopicOfInterest, topics_of_interest_parser
    from tools.tools import CustomSerpAPIWrapper, get_profile_url
    from third_parties import twitter


class LangChainRuntimeTests(unittest.TestCase):
    def test_profile_lookup_keeps_react_tool_and_output_contract(self):
        cases = (
            (
                linkedin_lookup_agent,
                "Crawl Google 4 linkedin profile page",
                "https://example.test/in/fixture",
                "https://example.test/in/fixture",
            ),
            (
                twitter_lookup_agent,
                "Crawl Google 4 Twitter profile page",
                "https://example.test/fixture",
                "fixture",
            ),
        )
        for module, tool, observation, output in cases:
            with self.subTest(module=module.__name__):
                model = FakeListChatModel(
                    responses=[
                        f"Thought: I should look up the profile.\nAction: {tool}\nAction Input: Fixture Person",
                        f"Thought: I have the result.\nFinal Answer: {output}",
                    ],
                )
                with (
                    patch.object(module, "ChatOpenAI", return_value=model),
                    patch.object(
                        module, "get_profile_url", return_value=observation
                    ) as search,
                ):
                    self.assertEqual(module.lookup("Fixture Person"), output)
                search.assert_called_once_with("Fixture Person")

    def test_existing_response_shape_uses_all_three_model_chains(self):
        normal = FakeListChatModel(
            responses=[
                '{"summary":"Fixture summary","facts":["Fixture fact"]}',
                '{"topics_of_interest":["Gardening","Music","Hiking"]}',
            ],
        )
        creative = FakeListChatModel(
            responses=[
                '{"ice_breakers":["What are you growing?","Where do you hike?"]}'
            ],
        )
        with (
            patch.object(
                ice_breaker,
                "linkedin_lookup_agent",
                return_value="https://example.test/in/fixture",
            ) as linkedin_lookup,
            patch.object(
                ice_breaker, "twitter_lookup_agent", return_value="fixture"
            ) as twitter_lookup,
            patch.object(
                ice_breaker,
                "scrape_linkedin_profile",
                return_value={"profile_pic_url": "https://example.test/photo.png"},
            ) as profile,
            patch.object(
                ice_breaker,
                "scrape_user_tweets",
                return_value=[{"text": "Gardening today."}],
            ) as tweets,
            patch.object(custom_chains, "llm", normal),
            patch.object(custom_chains, "llm_creative", creative),
        ):
            summary, interests, icebreakers, picture = ice_breaker.ice_break_with(
                "Fixture Person"
            )
        self.assertEqual(
            summary.to_dict(), {"summary": "Fixture summary", "facts": ["Fixture fact"]}
        )
        self.assertEqual(
            interests.to_dict(),
            {"topics_of_interest": ["Gardening", "Music", "Hiking"]},
        )
        self.assertEqual(
            icebreakers.to_dict(),
            {"ice_breakers": ["What are you growing?", "Where do you hike?"]},
        )
        self.assertEqual(picture, "https://example.test/photo.png")
        linkedin_lookup.assert_called_once_with(name="Fixture Person")
        twitter_lookup.assert_called_once_with(name="Fixture Person")
        profile.assert_called_once_with(
            linkedin_profile_url="https://example.test/in/fixture"
        )
        tweets.assert_called_once_with(username="fixture")

    def test_interest_parser_requires_interest_data(self):
        result = topics_of_interest_parser.parse('{"topics_of_interest":["Music"]}')
        self.assertIsInstance(result, TopicOfInterest)
        with self.assertRaises(OutputParserException):
            topics_of_interest_parser.parse('{"ice_breakers":["Hello"]}')

    def test_search_result_link_and_no_result_contract(self):
        wrapper = CustomSerpAPIWrapper._process_response
        self.assertEqual(
            wrapper(
                {
                    "organic_results": [
                        {"snippet": "A profile", "link": "https://example.test/fixture"}
                    ]
                }
            ),
            "https://example.test/fixture",
        )
        self.assertEqual(
            wrapper({"organic_results": []}), "No good search result found"
        )
        self.assertEqual(wrapper({}), "No good search result found")

    def test_serpapi_wrapper_uses_existing_result_selection(self):
        data = {
            "organic_results": [
                {"snippet": "A profile", "link": "https://example.test/fixture"}
            ]
        }
        with (
            patch.dict(os.environ, {"SERPAPI_API_KEY": "offline-test"}),
            patch.object(CustomSerpAPIWrapper, "results", return_value=data) as results,
        ):
            self.assertEqual(
                get_profile_url("Fixture Person"), "https://example.test/fixture"
            )
        results.assert_called_once_with("Fixture Person")

    @staticmethod
    def x_response(request, payload, status=200):
        response = requests.Response()
        response.status_code = status
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(payload).encode("utf-8")
        response.encoding = "utf-8"
        response.url = request.url
        response.request = request
        return response

    def test_official_x_sdk_uses_bearer_and_only_one_filtered_page(self):
        client = Client(bearer_token="offline-test")
        seen = []

        def respond(request, **kwargs):
            parsed = urlsplit(request.url)
            self.assertEqual((parsed.scheme, parsed.netloc), ("https", "api.x.com"))
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.headers["Authorization"], "Bearer offline-test")
            seen.append(parsed.path)
            if parsed.path == "/2/users/by/username/fixture":
                return self.x_response(
                    request,
                    {
                        "data": {
                            "id": "123456",
                            "name": "Fixture Person",
                            "username": "fixture",
                        }
                    },
                )
            self.assertEqual(parsed.path, "/2/users/123456/tweets")
            self.assertEqual(
                parse_qs(parsed.query),
                {"max_results": ["5"], "exclude": ["retweets,replies"]},
            )
            return self.x_response(
                request,
                {
                    "data": [{"id": "456789", "text": "Gardening today."}],
                    "meta": {"result_count": 1, "next_token": "fixture-page-token"},
                },
            )

        with (
            patch.object(twitter, "twitter_client", client),
            patch.object(client.session, "send", side_effect=respond),
        ):
            result = twitter.scrape_user_tweets("fixture")
        self.assertEqual(
            result,
            [
                {
                    "text": "Gardening today.",
                    "url": "https://twitter.com/fixture/status/456789",
                }
            ],
        )
        self.assertEqual(
            seen, ["/2/users/by/username/fixture", "/2/users/123456/tweets"]
        )

    def test_official_x_sdk_handles_empty_pages_and_invalid_names(self):
        client = Client(bearer_token="offline-test")
        responses = iter(
            (
                {
                    "data": {
                        "id": "123456",
                        "name": "Fixture Person",
                        "username": "fixture",
                    }
                },
                {"meta": {"result_count": 0}},
            )
        )

        def respond(request, **kwargs):
            return self.x_response(request, next(responses))

        with (
            patch.object(twitter, "twitter_client", client),
            patch.object(client.session, "send", side_effect=respond) as send,
        ):
            self.assertEqual(twitter.scrape_user_tweets("fixture"), [])
            with self.assertRaises(ValueError):
                twitter.scrape_user_tweets("")
            self.assertEqual(send.call_count, 2)

    def test_official_x_sdk_stops_on_missing_user_and_rate_limit(self):
        client = Client(bearer_token="offline-test")

        def no_user(request, **kwargs):
            return self.x_response(request, {})

        def rate_limit(request, **kwargs):
            return self.x_response(request, {"title": "Too Many Requests"}, status=429)

        with patch.object(twitter, "twitter_client", client):
            with patch.object(client.session, "send", side_effect=no_user) as send:
                with self.assertRaises(LookupError):
                    twitter.scrape_user_tweets("fixture")
                self.assertEqual(send.call_count, 1)
            with patch.object(client.session, "send", side_effect=rate_limit) as send:
                with self.assertRaises(requests.HTTPError):
                    twitter.scrape_user_tweets("fixture")
                self.assertEqual(send.call_count, 1)

    def test_supported_openai_sdk_chat_request_and_response(self):
        seen = []

        def respond(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/v1/chat/completions")
            data = json.loads(request.content)
            self.assertEqual(data["model"], "gpt-3.5-turbo")
            self.assertEqual(data["messages"][0]["role"], "user")
            self.assertIn("Fixture Person", data["messages"][0]["content"])
            seen.append(data)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-fixture",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-3.5-turbo",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"summary":"Fixture","facts":["Fact"]}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            model = ChatOpenAI(
                model="gpt-3.5-turbo",
                temperature=0,
                api_key="offline-test",
                base_url="https://fixture.test/v1",
                http_client=client,
                max_retries=0,
            )
            with patch.object(custom_chains, "llm", model):
                result = custom_chains.get_summary_chain().invoke(
                    {"information": {"name": "Fixture Person"}, "twitter_posts": []}
                )
        self.assertEqual(json.loads(result), {"summary": "Fixture", "facts": ["Fact"]})
        self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
