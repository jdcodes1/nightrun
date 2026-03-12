"""Extended auth tests."""
import pytest
from nightrun.auth.sso import SSOManager, SSOConfig, SSOUser
from nightrun.auth.audit import AuditLogger, AuditAction, AccessControl
from nightrun.auth.dpia import DPIAManager, DataCategory, RiskLevel


class TestSSOExtended:
    def test_validate_session(self):
        mgr = SSOManager(secret_key="test-key")
        user = mgr.process_response("mock")
        # Find the token
        token = list(mgr._sessions.keys())[0]
        validated = mgr.validate_session(token)
        assert validated is not None
        assert validated.email == user.email

    def test_validate_invalid_session(self):
        mgr = SSOManager(secret_key="test-key")
        assert mgr.validate_session("invalid-token") is None

    def test_revoke_nonexistent(self):
        mgr = SSOManager(secret_key="test-key")
        assert not mgr.revoke_session("nonexistent")

    def test_revoke_session(self):
        mgr = SSOManager(secret_key="test-key")
        mgr.process_response("mock")
        token = list(mgr._sessions.keys())[0]
        assert mgr.revoke_session(token)
        assert mgr.validate_session(token) is None


class TestAccessControlExtended:
    def test_no_roles_defaults_viewer(self):
        ac = AccessControl()
        # User with no assigned role gets viewer by default
        assert not ac.check_permission("nobody", "session.create")
        assert ac.get_user_roles("nobody") == set()

    def test_multiple_roles(self):
        ac = AccessControl()
        ac.assign_role("u1", "viewer")
        ac.assign_role("u1", "user")
        assert ac.check_permission("u1", "session.create")


class TestAuditExtended:
    def test_query_by_action(self):
        logger = AuditLogger()
        logger.log(AuditAction.LOGIN, "u1")
        logger.log(AuditAction.SESSION_CREATE, "u1")
        logger.log(AuditAction.LOGIN, "u2")
        results = logger.query(action="auth.login")
        assert len(results) == 2

    def test_query_by_resource_type(self):
        logger = AuditLogger()
        logger.log(AuditAction.SESSION_CREATE, "u1", "session", "s1")
        logger.log(AuditAction.DATASET_UPLOAD, "u1", "dataset", "d1")
        results = logger.query(resource_type="session")
        assert len(results) == 1

    def test_failed_action(self):
        logger = AuditLogger()
        entry = logger.log(AuditAction.LOGIN_FAILED, "u1", success=False)
        assert not entry.success


class TestDPIAExtended:
    def test_portability_request(self):
        mgr = DPIAManager()
        mgr.record_consent("u1", "training", True)
        result = mgr.handle_data_subject_request("u1", "portability")
        assert result["format"] == "json"

    def test_unknown_request_type(self):
        mgr = DPIAManager()
        result = mgr.handle_data_subject_request("u1", "unknown")
        assert "error" in result

    def test_high_risk_assessment(self):
        mgr = DPIAManager()
        item = mgr.add_inventory_item(name="Sensitive Data", category=DataCategory.SENSITIVE)
        assessment = mgr.assess_risk(item.id, RiskLevel.CRITICAL, likelihood=5, impact=5)
        assert assessment.residual_risk in (RiskLevel.HIGH, RiskLevel.CRITICAL)

    def test_cross_border_report(self):
        mgr = DPIAManager()
        mgr.add_inventory_item(name="EU Data", category=DataCategory.PERSONAL, cross_border=True)
        mgr.add_inventory_item(name="Local Data", category=DataCategory.TECHNICAL, cross_border=False)
        report = mgr.generate_report()
        assert report["cross_border_transfers"] == 1
