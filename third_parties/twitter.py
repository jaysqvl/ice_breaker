import os
import re

from xdk import Client

twitter_client = Client(bearer_token=os.environ["TWITTER_BEARER_TOKEN"])


def scrape_user_tweets(username, num_tweets=5):
    """Return the text and URL of a user's original posts from the first page."""
    if not re.fullmatch(r"[A-Za-z0-9_]{1,20}", username):
        raise ValueError("Invalid X username")

    user = twitter_client.users.get_by_username(username=username).data
    if user is None:
        raise LookupError(f"X user {username!r} was not found")

    pages = twitter_client.users.get_posts(
        id=user.id, max_results=num_tweets, exclude=["retweets", "replies"]
    )
    page = next(pages, None)
    if page is None or not page.data:
        return []
    return [
        {
            "text": tweet.text,
            "url": f"https://twitter.com/{username}/status/{tweet.id}",
        }
        for tweet in page.data
    ]


if __name__ == "__main__":
    print(scrape_user_tweets(username="hwchase17"))
