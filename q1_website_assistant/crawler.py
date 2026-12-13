
import argparse
import json
import time
import requests

from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from bs4 import BeautifulSoup
from protego import Protego


BASE_URL = "https://www.alphatec.co.in/"
DOMAIN = "www.alphatec.co.in"
USER_AGENT = "AlphatecAssignmentBot"
OUTPUT_FILE = Path("data/pages.json")


def clean_url(url):
    """Keep only relevant internal website URLs."""

    parsed = urlsplit(url)

    if parsed.scheme != "https" or parsed.netloc != DOMAIN:
        return None

    path = parsed.path or "/"

    # Skip WordPress internal resources
    if path.startswith(("/wp-admin", "/wp-json", "/wp-content")):
        return None

    # Skip query-based URLs during the initial crawl
    if parsed.query:
        return None

    # Skip non-HTML files
    if path.lower().endswith((
        ".jpg", ".jpeg", ".png", ".gif",
        ".webp", ".svg", ".pdf", ".zip",
        ".mp4", ".mp3", ".css", ".js", ".xml"
    )):
        return None

    # Remove fragments such as #contact
    return BASE_URL.rstrip("/") + path


def get_robots_rules(session):
    """Read the website's robots.txt rules."""

    response = session.get(
        urljoin(BASE_URL, "robots.txt"),
        timeout=20,
        allow_redirects=False
    )

    if response.status_code in (404, 410):
        return Protego.parse("")

    if response.status_code != 200:
        raise RuntimeError(
            f"Cannot verify robots.txt: HTTP {response.status_code}"
        )

    if "text/html" in response.headers.get("Content-Type", ""):
        raise RuntimeError("Unexpected HTML response for robots.txt")

    return Protego.parse(response.text)


def extract_text(soup):
    """Remove unnecessary HTML and extract readable text."""

    content = soup.find("main") or soup.body or soup

    for tag in content.select(
        "script, style, noscript, nav, iframe, form"
    ):
        tag.decompose()

    return " ".join(content.get_text(" ", strip=True).split())


def crawl_website(max_pages=0):
    """Discover pages using BFS and collect their content."""

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    robots = get_robots_rules(session)

    # Respect at least one second between requests
    delay = max(1.0, robots.crawl_delay(USER_AGENT) or 0)

    rate = robots.request_rate(USER_AGENT)

    if rate and rate.requests > 0:
        delay = max(delay, rate.seconds / rate.requests)

    queue = deque([BASE_URL])
    visited = set()
    pages = []
    attempts = 0

    while queue:

        if max_pages and attempts >= max_pages:
            break

        url = queue.popleft()

        if url in visited:
            continue

        visited.add(url)

        if not robots.can_fetch(url, USER_AGENT):
            print(f"Blocked by robots.txt: {url}")
            continue

        try:
            time.sleep(delay)
            attempts += 1

            print(f"Crawling: {url}")

            response = session.get(
                url,
                timeout=20,
                allow_redirects=False
            )

            if response.status_code in (429, 503):
                print("Server is busy or rate-limiting. Stopping.")
                break

            if response.is_redirect:
                target = clean_url(
                    urljoin(url, response.headers["Location"])
                )

                if target and target not in visited:
                    queue.append(target)

                continue

            response.raise_for_status()

            if "text/html" not in response.headers.get(
                "Content-Type", ""
            ):
                continue

            soup = BeautifulSoup(response.text, "html.parser")

            # Discover internal links before cleaning HTML
            for link in soup.find_all("a", href=True):

                absolute_url = urljoin(url, link["href"])
                internal_url = clean_url(absolute_url)

                if internal_url and internal_url not in visited:
                    queue.append(internal_url)

            title = soup.title.get_text(
                strip=True
            ) if soup.title else ""

            text = extract_text(soup)

            if text:
                pages.append({
                    "url": url,
                    "title": title,
                    "text": text
                })

                print(f"Saved page {len(pages)}")

        except requests.RequestException as error:
            print(f"Failed to crawl {url}: {error}")

    session.close()

    if not pages:
        raise RuntimeError("No website pages were collected.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            pages,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nCrawling finished!")
    print(f"Pages collected: {len(pages)}")
    print(f"Requests attempted: {attempts}")
    print(f"Pages remaining in queue: {len(set(queue) - visited)}")
    print(f"Data saved to: {OUTPUT_FILE}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Maximum page requests; 0 means no limit"
    )

    args = parser.parse_args()

    crawl_website(args.max_pages)
