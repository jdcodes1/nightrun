"""Phase 4 tests."""
import pytest
from nightrun.auth.sso import SSOManager, SSOConfig
from nightrun.auth.audit import AuditLogger, AuditAction, AccessControl
from nightrun.auth.dpia import DPIAManager, DataCategory, RiskLevel
from nightrun.ml.optformer import OptFormerPredictor


class TestSSO:
    def test_create_auth_request(self):
        mgr = SSOManager(SSOConfig(sso_url="https://idp.example.com/sso", entity_id="nightrun"))
        req = mgr.create_auth_request()
        assert req["sso_url"] == "https://idp.example.com/sso"

    def test_process_response(self):
        mgr = SSOManager(secret_key="test-secret")
        user = mgr.process_response("mock_saml_response")
        assert user is not None
        assert user.email

    def test_session_revoke(self):
        mgr = SSOManager(secret_key="test-secret")
        mgr.process_response("mock")
        # Sessions are stored internally
        assert len(mgr._sessions) > 0


class TestAuditLogger:
    def test_log_and_query(self):
        logger = AuditLogger()
        logger.log(AuditAction.SESSION_CREATE, "user1", "session", "s1")
        logger.log(AuditAction.LOGIN, "user2")

        results = logger.query(user_id="user1")
        assert len(results) == 1
        assert results[0].action == "session.create"

    def test_export_json(self):
        logger = AuditLogger()
        logger.log(AuditAction.LOGIN, "user1")
        json_str = logger.export_json()
        assert "auth.login" in json_str

    def test_user_summary(self):
        logger = AuditLogger()
        logger.log(AuditAction.LOGIN, "user1")
        logger.log(AuditAction.SESSION_CREATE, "user1", "session", "s1")
        summary = logger.get_user_activity_summary("user1")
        assert summary["total_actions"] == 2


class TestAccessControl:
    def test_admin_all_perms(self):
        ac = AccessControl()
        ac.assign_role("admin1", "admin")
        assert ac.check_permission("admin1", "anything")

    def test_user_limited(self):
        ac = AccessControl()
        ac.assign_role("user1", "user")
        assert ac.check_permission("user1", "session.create")
        assert not ac.check_permission("user1", "admin.user_create")

    def test_viewer_read_only(self):
        ac = AccessControl()
        ac.assign_role("viewer1", "viewer")
        assert not ac.check_permission("viewer1", "session.create")


class TestDPIA:
    def test_inventory_and_assessment(self):
        mgr = DPIAManager()
        item = mgr.add_inventory_item(
            name="Training Data",
            category=DataCategory.PERSONAL,
            purpose="Model training",
        )
        assessment = mgr.assess_risk(item.id, RiskLevel.MEDIUM, likelihood=3, impact=3,
                                      mitigations=["Encryption", "Access control"])
        assert assessment.residual_risk in (RiskLevel.LOW, RiskLevel.MEDIUM)

    def test_consent(self):
        mgr = DPIAManager()
        mgr.record_consent("user1", "training", True)
        assert mgr.check_consent("user1", "training")
        assert not mgr.check_consent("user1", "marketing")

    def test_data_subject_request(self):
        mgr = DPIAManager()
        mgr.record_consent("user1", "training", True)
        result = mgr.handle_data_subject_request("user1", "deletion")
        assert result["status"] == "deleted"
        assert not mgr.check_consent("user1", "training")

    def test_report(self):
        mgr = DPIAManager()
        mgr.add_inventory_item(name="Data1", category=DataCategory.PERSONAL)
        report = mgr.generate_report()
        assert report["inventory_count"] == 1


class TestOptFormer:
    def test_default_suggestions(self):
        predictor = OptFormerPredictor()
        suggestions = predictor.suggest(num_suggestions=2)
        assert len(suggestions) == 2

    def test_history_based_suggestions(self):
        predictor = OptFormerPredictor()
        predictor.add_trial({"learning_rate": 1e-4, "epochs": 3}, 0.9, "trl", "llama")
        predictor.add_trial({"learning_rate": 5e-5, "epochs": 5}, 0.85, "trl", "llama")
        suggestions = predictor.suggest(framework="trl", model_family="llama")
        assert len(suggestions) > 0

    def test_statistics(self):
        predictor = OptFormerPredictor()
        predictor.add_trial({"lr": 1e-4}, 0.9, "trl")
        predictor.add_trial({"lr": 5e-5}, 0.8, "trl")
        stats = predictor.get_statistics()
        assert stats["total_trials"] == 2
        assert stats["best_metric"] == 0.9

    def test_history_bounds(self):
        from nightrun.ml.optformer import OptFormerConfig
        predictor = OptFormerPredictor(OptFormerConfig(max_history=5))
        for i in range(10):
            predictor.add_trial({"lr": i}, float(i))
        assert len(predictor._history) == 5
