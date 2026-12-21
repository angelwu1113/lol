"""Import explicit registered positions from saved public split roster pages."""

from datetime import UTC, datetime

from bs4 import BeautifulSoup

SPLITS = (
    ("lcs/lock-in", "LCS - Split 1 2026", "2026-01-24", "2026-03-03", "2026-03-01"),
    ("lcs/spring", "LCS - Split 2 2026", "2026-04-04", "2026-06-16", "2026-06-14"),
    ("lcs/summer", "LCS - Split 3 2026", "2026-07-25", "2026-10-06", "2026-10-04"),
    ("lec/versus", "LEC - LEC Versus 2026", "2026-01-17", "2026-03-03", "2026-03-01"),
    ("lec/spring", "LEC - Spring 2026", "2026-03-28", "2026-06-09", "2026-06-07"),
)

# Spellings used by the publisher and by the league's sponsored broadcast names.
TEAM_ALIASES = {
    "Cloud9": ("Cloud9 Kia",), "Team Liquid": ("Team Liquid Alienware",),
    "G2 Esports": ("G2",),
}


def split_sources(external):
    for slug, event, start, end, dated in SPLITS:
        cache = external / "oracle" / (slug.replace("/", "-") + ".html")
        if not cache.is_file():
            continue
        page = BeautifulSoup(cache.read_text(encoding="utf-8"), "html.parser")
        heading = page.select_one("#plantillas-t")
        if heading is None:
            continue
        section = heading.find_parent("section")
        if section is None or "Roster registered for" not in section.get_text(" ", strip=True):
            continue
        entries = []
        for team in section.select(".quals > .qual"):
            label = team.select_one("h3 a.tc span")
            if label is None:
                continue
            name = label.get_text(strip=True)
            for person in team.select("ul > li"):
                position = person.find("small")
                if position is None:
                    continue
                role = position.get_text(strip=True)
                position.extract()
                handle = person.get_text(" ", strip=True)
                for alias in (name, *TEAM_ALIASES.get(name, ())):
                    entries.append({"team": alias, "handle": handle, "role": role})
        if entries:
            yield {"event": event, "start": start, "end": end, "source_date": dated,
                   "accessed_at": datetime.fromtimestamp(cache.stat().st_mtime, UTC).isoformat(),
                   "url": f"https://leggends.lol/competitions/{slug}/#plantillas-t",
                   "title": f"LEGGENDS registered rosters · {event}", "roles": entries}
