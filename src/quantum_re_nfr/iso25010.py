"""Short paraphrased descriptions of ISO/IEC 25010 quality sub-characteristics.

Each NFR label of the datasets is mapped to the sub-characteristics that
describe it. The texts are written in our own words (they are *not* quotations
of the standard) and are only used to seed the "sub-senses" of every label in
the density-matrix classifier (Direction A of the journal extension).

Labels that the standard does not cover (``legal``, ``other``) receive short
hand-written descriptions; this is stated explicitly in the paper.
"""

from __future__ import annotations

ISO25010_SENSES: dict[str, dict[str, str]] = {
    "availability": {
        "availability": "The system is operational and accessible to users when it is required, for a stated share of time, e.g. 24 hours a day with limited downtime.",
        "uptime_schedule": "The service is available during specified hours and maintenance windows, and scheduled outages are limited.",
        "recoverability": "After an interruption the system restores service and data quickly so that users can continue working.",
    },
    "fault_tolerance": {
        "fault_tolerance": "The system keeps operating as intended despite hardware or software faults, failing components or invalid input.",
        "recoverability": "After a failure the system recovers its data and re-establishes the desired state without loss.",
        "maturity": "The system meets reliability needs under normal operation and handles errors gracefully without crashing.",
    },
    "legal": {
        "regulatory_compliance": "The system complies with laws, government regulations and legal obligations that apply to the domain.",
        "standards_compliance": "The product conforms to mandated standards, policies, certifications or contractual rules.",
        "licensing_audit": "The product respects licensing, copyright and privacy legislation and keeps records required for audits.",
    },
    "look_and_feel": {
        "ui_aesthetics": "The user interface is pleasing and satisfying to look at, with consistent colours, fonts, layout and style.",
        "branding": "The appearance of the product follows the corporate branding, colour scheme and visual identity.",
        "presentation": "Screens, reports and displays present information in a clear, attractive and professional way.",
    },
    "maintainability": {
        "modifiability": "The product can be changed, corrected or extended effectively and efficiently without introducing defects.",
        "modularity": "The system is composed of separate components so that a change to one has minimal impact on others.",
        "analysability_testability": "Faults and the impact of changes can be diagnosed, and the software can be tested and updated easily.",
        "reusability": "Components can be reused to build other systems or updated with new versions.",
    },
    "operability": {
        "operability": "The system has attributes that make it easy to operate, administer and control in its operational environment.",
        "operational_environment": "The product runs in the specified operational environment, interfaces with existing systems and supports administration tasks.",
        "monitoring": "Operators can monitor, configure, back up and manage the system during day-to-day operation.",
    },
    "performance": {
        "time_behaviour": "The response time, processing time and throughput of the system meet requirements, e.g. respond within a few seconds.",
        "resource_utilisation": "The amounts and types of resources such as memory, CPU and bandwidth used by the system stay within limits.",
        "capacity": "The maximum limits of the system, such as number of transactions or records handled, meet requirements.",
    },
    "portability": {
        "adaptability": "The product can be adapted to different hardware, software, operating systems or usage environments.",
        "installability": "The product can be installed and uninstalled successfully in a specified environment.",
        "replaceability": "The product can replace another software product for the same purpose in the same environment.",
    },
    "scalability": {
        "scalability": "The system can handle growing workload, number of users or data volume by adding resources without redesign.",
        "capacity_growth": "The system supports an increasing number of concurrent users, transactions and stored records over time.",
        "elasticity": "The product can scale up or down its capacity to adapt to changes in demand.",
    },
    "security": {
        "confidentiality": "Data is accessible only to those authorised to have access, and unauthorised disclosure is prevented.",
        "integrity": "The system prevents unauthorised access to, or modification of, programs and data.",
        "authenticity_access": "The identity of users is verified, e.g. by login and password, and access is restricted by roles and permissions.",
        "accountability_nonrepudiation": "Actions and events can be traced to the user who performed them and proven to have taken place, e.g. by audit logs.",
    },
    "usability": {
        "learnability": "Users can learn to use the system effectively within a short training time.",
        "ease_of_use": "Users can achieve their goals with effectiveness, efficiency and satisfaction, with intuitive navigation.",
        "error_protection": "The system protects users against making errors and helps them to recover from mistakes.",
        "accessibility": "The product can be used by people with the widest range of characteristics and capabilities, including disabilities.",
    },
    "other": {
        "general_quality": "A general quality constraint of the system that does not fit a specific quality characteristic.",
        "constraint": "A design, implementation or project constraint that the system must satisfy.",
    },
    # Labels used by the PROMISE_exp naming scheme.
    "operational": {
        "operability": "The system has attributes that make it easy to operate, administer and control in its operational environment.",
        "operational_environment": "The product runs in the specified operational environment, interfaces with existing systems and supports administration tasks.",
        "monitoring": "Operators can monitor, configure, back up and manage the system during day-to-day operation.",
    },
}


# Characteristic-level labels of the hierarchical ISO/IEC 25010 dataset.
# Kept separate from ISO25010_SENSES so that the NICE / PROMISE_exp
# experiments (whose "usability" excludes operability and look & feel) are unchanged.
_S = ISO25010_SENSES
CHARACTERISTIC_SENSES: dict[str, dict[str, str]] = {
    "performance_efficiency": _S["performance"],
    "compatibility": {
        "co_existence": "The product performs its functions efficiently while sharing a common environment and resources with other products, without harming them.",
        "interoperability": "The system exchanges information with other systems and uses the information that has been exchanged, through standard interfaces and formats.",
    },
    "usability": {**_S["usability"], "operability": _S["operability"]["operability"], "ui_aesthetics": _S["look_and_feel"]["ui_aesthetics"]},
    "reliability": {
        "maturity": _S["fault_tolerance"]["maturity"],
        "availability": _S["availability"]["availability"],
        "fault_tolerance": _S["fault_tolerance"]["fault_tolerance"],
        "recoverability": _S["fault_tolerance"]["recoverability"],
    },
    "security": _S["security"],
    "maintainability": {**_S["maintainability"],
                        "testability": "The system can be tested effectively, with test criteria that can be established and executed."},
    "portability": _S["portability"],
}

# Sub-characteristic (leaf) labels: one description each, taken from the senses above.
_LEAF = {
    "time_behaviour": ("performance", "time_behaviour"),
    "resource_utilisation": ("performance", "resource_utilisation"),
    "capacity": ("performance", "capacity"),
    "co_existence": ("compatibility", "co_existence"),
    "interoperability": ("compatibility", "interoperability"),
    "appropriateness_recognisability": ("usability", "ease_of_use"),
    "learnability": ("usability", "learnability"),
    "operability": ("operability", "operability"),
    "user_error_protection": ("usability", "error_protection"),
    "user_interface_aesthetics": ("look_and_feel", "ui_aesthetics"),
    "accessibility": ("usability", "accessibility"),
    "maturity": ("fault_tolerance", "maturity"),
    "recoverability": ("fault_tolerance", "recoverability"),
    "confidentiality": ("security", "confidentiality"),
    "integrity": ("security", "integrity"),
    "non_repudiation": ("security", "accountability_nonrepudiation"),
    "accountability": ("security", "accountability_nonrepudiation"),
    "authenticity": ("security", "authenticity_access"),
    "modularity": ("maintainability", "modularity"),
    "reusability": ("maintainability", "reusability"),
    "analysability": ("maintainability", "analysability_testability"),
    "modifiability": ("maintainability", "modifiability"),
    "testability": ("maintainability", "analysability_testability"),
    "adaptability": ("portability", "adaptability"),
    "installability": ("portability", "installability"),
    "replaceability": ("portability", "replaceability"),
}
LEAF_SENSES = {leaf: {sense: {**ISO25010_SENSES, **CHARACTERISTIC_SENSES}[label][sense]} for leaf, (label, sense) in _LEAF.items()}
# leaves whose name equals a characteristic-level label keep their own entry
LEAF_SENSES["availability"] = {"availability": ISO25010_SENSES["availability"]["availability"]}
LEAF_SENSES["fault_tolerance"] = {"fault_tolerance": ISO25010_SENSES["fault_tolerance"]["fault_tolerance"]}


def senses_for(label: str, scheme: str = "nice") -> dict[str, str]:
    """Sub-sense descriptions of a label (empty if unknown).

    scheme: "nice" (NICE / PROMISE_exp labels), "char" (ISO characteristics of
    the hierarchical dataset) or "sub" (ISO sub-characteristics)."""
    table = {"char": CHARACTERISTIC_SENSES, "sub": LEAF_SENSES}.get(scheme, ISO25010_SENSES)
    return table.get(label, {})


def scheme_of(dataset_name: str) -> str:
    if dataset_name.startswith("iso25010_char"):
        return "char"
    if dataset_name.startswith("iso25010_sub"):
        return "sub"
    return "nice"


def label_definition(label: str) -> str:
    """A single-paragraph definition (all senses joined), used for k = 1."""
    return " ".join(senses_for(label).values())
