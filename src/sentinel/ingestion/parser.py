"""Drain3-based log template miner.

Drain3 clusters raw log lines into templates with parameter placeholders.
This drastically reduces vocabulary for downstream embedding and lets the
agent reason over event *kinds* instead of an unbounded stream of strings.

We use the in-memory persistence backend; for prod you'd swap to Redis or
file persistence to share template state across workers.
"""

from __future__ import annotations

from dataclasses import dataclass

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from sentinel.logging import get_logger
from sentinel.schemas import LogEvent

log = get_logger(__name__)


@dataclass
class ParsedTemplate:
    template_id: int
    template: str
    cluster_size: int


def build_miner() -> TemplateMiner:
    """Return a configured TemplateMiner.

    Defaults chosen to match Loghub paper settings (sim_th=0.4, depth=4) which
    work well for HDFS/BGL out of the box.
    """
    cfg = TemplateMinerConfig()
    cfg.load(None)  # sane defaults
    cfg.profiling_enabled = False
    cfg.drain_sim_th = 0.4
    cfg.drain_depth = 4
    cfg.drain_max_children = 100
    cfg.drain_max_clusters = 1024
    return TemplateMiner(config=cfg)


class TemplateParser:
    """Stateful template miner that annotates LogEvents in place."""

    def __init__(self) -> None:
        self.miner = build_miner()

    def add(self, event: LogEvent) -> ParsedTemplate:
        """Update the miner with one event and annotate it with template info."""
        # Use the message body (post-prefix) for better template quality.
        body = (
            event.parameters.get("message") or event.raw
            if isinstance(event.parameters.get("message"), str)
            else event.raw
        )
        result = self.miner.add_log_message(body)
        parsed = ParsedTemplate(
            template_id=int(result["cluster_id"]),
            template=str(result["template_mined"]),
            cluster_size=int(result["cluster_size"]),
        )
        event.template = parsed.template
        event.template_id = parsed.template_id
        return parsed

    def all_templates(self) -> list[ParsedTemplate]:
        clusters = self.miner.drain.clusters
        return [
            ParsedTemplate(
                template_id=int(c.cluster_id),
                template=str(c.get_template()),
                cluster_size=int(c.size),
            )
            for c in clusters
        ]
