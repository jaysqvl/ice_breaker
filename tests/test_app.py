import os
import ssl
import unittest
from unittest.mock import patch

import certifi
import requests

OFFLINE_PROVIDER_ENV = {
    "OPENAI_API_KEY": "offline-test",
    "TWITTER_BEARER_TOKEN": "offline-test",
    "TWITTER_API_KEY": "offline-test",
    "TWITTER_API_SECRET": "offline-test",
    "TWITTER_ACCESS_TOKEN": "offline-test",
    "TWITTER_ACCESS_SECRET": "offline-test",
}

with patch.dict(os.environ, OFFLINE_PROVIDER_ENV):
    import app
    from output_parsers import IceBreaker, Summary, TopicOfInterest


class AppTests(unittest.TestCase):
    def test_requests_uses_certifi_bundle(self):
        self.assertEqual(requests.certs.where(), certifi.where())
        context = ssl.create_default_context(cafile=certifi.where())
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)

    def test_index_serves_the_page(self):
        response = app.app.test_client().get("/")
        self.assertEqual(response.status_code, 200)

    def test_process_serializes_the_existing_response(self):
        result = (
            Summary(summary="Fixture summary", facts=["Fixture fact"]),
            TopicOfInterest(topics_of_interest=["Gardening"]),
            IceBreaker(ice_breakers=["What are you growing?"]),
            "https://example.test/photo.png",
        )
        with patch.object(app, "ice_break_with", return_value=result) as lookup:
            response = app.app.test_client().post("/process", data={"name": "Fixture"})
        lookup.assert_called_once_with(name="Fixture")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["summary_and_facts"], result[0].to_dict())
        self.assertEqual(response.get_json()["interests"], result[1].to_dict())
        self.assertEqual(response.get_json()["ice_breakers"], result[2].to_dict())
        self.assertEqual(response.get_json()["picture_url"], result[3])

    def test_process_requires_a_name(self):
        with patch.object(app, "ice_break_with") as lookup:
            response = app.app.test_client().post("/process", data={})
        self.assertEqual(response.status_code, 400)
        lookup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
