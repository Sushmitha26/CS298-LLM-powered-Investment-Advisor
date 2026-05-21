def test_project_structure():
    """
    Simple test to verify that the test suite is running.
    """
    assert True

def test_imports():
    """
    Test that key modules can be imported.
    """
    try:
        from src.api.main import app
        from src.rag.pipeline import RAGPipeline
        from src.models.investment_scoring import InvestmentScoringModel
    except ImportError as e:
        assert False, f"Failed to import modules: {e}"

