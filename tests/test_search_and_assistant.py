import pandas as pd

from src.research_assistant import answer_question
from src.search import search_grievances


def sample_frame():
    return pd.DataFrame([
        {"case_id": "SYN-1", "complaint_text": "Certificate verification pending", "district": "Demo North",
         "department": "Revenue", "category": "Certificate", "reopened": True, "source": "synthetic"},
        {"case_id": "SYN-2", "complaint_text": "Portal status not updating", "district": "Demo South",
         "department": "Revenue", "category": "Portal", "reopened": False, "source": "synthetic"},
    ])


def test_global_search_matches_multiple_fields_and_is_case_insensitive():
    frame = sample_frame()
    assert search_grievances(frame, "demo north")["case_id"].tolist() == ["SYN-1"]
    assert search_grievances(frame, "PORTAL")["case_id"].tolist() == ["SYN-2"]
    assert len(search_grievances(frame, "  ")) == 2
    assert search_grievances(frame, "no match").empty


def test_assistant_answers_from_current_frame_and_shows_source():
    result = answer_question("Which district has the most cases?", sample_frame())
    assert "Demo North" in result["answer"]
    assert result["evidence"][0]["Cases"] == 1
    assert result["source"] == "synthetic"


def test_assistant_declines_to_guess_on_unknown_question():
    result = answer_question("What did the minister decide?", sample_frame())
    assert "do not have evidence" in result["answer"]
    assert result["evidence"] == []


def test_assistant_requires_saved_clusters_for_repeat_questions():
    result = answer_question("Which issue repeats?", sample_frame(), clusters=[])
    assert "No saved cluster analysis" in result["answer"]
