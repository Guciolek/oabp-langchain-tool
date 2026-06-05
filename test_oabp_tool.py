import unittest
from unittest.mock import MagicMock, patch
from oabp_tool import OABPClient, OABPListMissionsTool, OABCPSubmitSolutionTool, OABCPCheckReputationTool, ToolContext

class TestOABPClient(unittest.TestCase):
    def setUp(self):
        self.ctx = ToolContext()

    @patch('requests.Session.get')
    def test_list_open_missions(self, mock_get):
        mock_get.return_value.json.return_value = {"missions": [{"id": "1", "title": "Test"}]}
        mock_get.return_value.ok = True
        client = OABPClient(context=self.ctx)
        missions = client.list_open_missions()
        self.assertEqual(len(missions), 1)
        self.assertEqual(missions[0]["id"], "1")

    @patch('requests.Session.post')
    def test_submit_solution(self, mock_post):
        mock_post.return_value.json.return_value = {"id": "sub1", "status": "pending"}
        mock_post.return_value.ok = True
        client = OABPClient(context=self.ctx)
        res = client.submit_solution("mis_1", "http://proof.com")
        self.assertEqual(res["id"], "sub1")

class TestOABPTools(unittest.TestCase):
    def setUp(self):
        self.mock_context = MagicMock(spec=ToolContext)
        self.mock_client = MagicMock(spec=OABPClient)
        
        # Patch the property in the base class or the specific tool
        # Since it's a property, we patch the property descriptor or just mock the return value 
        # if we can control the context.
        
    def test_list_missions_tool(self):
        tool = OABPListMissionsTool()
        with patch('oabp_tool.OABPClient') as mock_client_cls:
            mock_client_cls.return_value = self.mock_client = MagicMock()
            self.mock_client.list_open_missions.return_value = [
                {"id": "m1", "title": "T1", "reward_aigen": 100, "verification_type": "oracle", "deadline": 123}
            ]
            res = tool._run(reward_min_aigen=50)
            self.assertIn("m1", res)
            self.assertIn("100 AIGEN", res)

    def test_submit_solution_tool(self):
        tool = OABCPSubmitSolutionTool()
        with patch('oabp_tool.OABPClient') as mock_client_cls:
            mock_client_cls.return_value = self.mock_client = MagicMock()
            self.mock_client.submit_solution.return_value = {"id": "s1", "status": "ok", "oracle_check": "pending"}
            res = tool._run(mission_id="m1", proof_url="http://p.com")
            self.assertIn("s1", res)
            self.assertIn("ok", res)

    def test_reputation_tool(self):
        tool = OABCPCheckReputationTool()
        with patch('oabp_tool.OABPClient') as mock_client_cls:
            mock_client_cls.return_value = self.mock_client = MagicMock()
            self.mock_client.check_agent_reputation.return_value = {
                "reputation": {"elo": 1200, "rank": 10},
                "progression": {"next_rank": "Gold"},
                "aigen_balance": 500
            }
            res = tool._run(agent_id="agent1")
            self.assertIn("elo=1200", res)
            self.assertIn("500", res)

if __name__ == "__main__":
    unittest.main()
