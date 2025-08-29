from __future__ import annotations
from typing import List
from dataclasses import dataclass
import os
from openai import OpenAI
from chunking import Chunk
from dotenv import load_dotenv

load_dotenv(override=True)

@dataclass
class Summary:
    text: str
    word_count: int

class SummaryAgent:
    def __init__(self, model: str = "gpt-4o-mini", word_limit: int = 500):
        api_key=os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing OPENAI_API_KEY in environment vatiables.")
        self.client=OpenAI(api_key=api_key)
        self.model=model
        self.word_limit = word_limit
    
    def summarize(self, chunks: List[Chunk]) -> Summary:
        """Summarize a list of text chunks into a structured summary."""
        combined_text = "\n\n".join(c.text for c in chunks)

        prompt = f"""
You are an Subject Matter Expert(SME)/ Knowledge Management Specialist(KMS). 

You are responsible for designing, implementing, and maintaining systems that support the efficient 
organization, retrieval, and dissemination of knowledge across the enterprise. This role plays a 
critical part in enabling informed decision-making, enhancing collaboration, and driving operational 
excellence.

Ensure that the organization's knowledge assets are accurate, relevant, and valuable.

Summarize the following document into around {self.word_limit} words.

- Goal:
You should find Accurate information on the replicable content, technological innovation, 
non-tech contents, business area it applies to, function area, project type and details, 
lessons learned, best practices, opportunities for improvements, recommendations 

The primary activities of a SME are:
1. Content Authority and Validation
SMEs provide authoritative insights and validate the accuracy of knowledge content. They ensure that documentation, FAQs, training materials, and knowledge articles reflect current best practices and standards.
2. Knowledge Capture and Structuring
They help identify and extract critical tacit knowledge from their domain, translating it into structured, reusable formats that can be stored in KM systems.
3. Collaboration with KM Teams
SMEs work closely with knowledge managers, technical writers, and IT teams to design workflows, categorize content, and define metadata and taxonomy relevant to their area of expertise.
4. Continuous Improvement
They regularly review and update content to reflect changes in processes, technologies, or regulations, ensuring the KM system remains current and useful.
5. Training and Enablement
SMEs often contribute to onboarding and training programs by sharing domain-specific knowledge and mentoring other employees.
6. Feedback and Analytics
They analyze usage data and user feedback to identify gaps in knowledge coverage and recommend improvements.

- Backstory:
The SME is a person with
1. Proven experience in knowledge management, information architecture, or enterprise content systems.
2. Strong analytical and communication skills.
3. Familiarity with KM platforms, taxonomy design, and metadata standards.

The SME is expected to get involved to 
1. Develop and manage knowledge management frameworks and tools.
2. Facilitate the capture, classification, and sharing of institutional knowledge.
3. Collaborate with cross-functional teams to ensure knowledge assets are accurate, accessible, and aligned with business goals.
4. Monitor usage patterns and continuously improve knowledge systems based on user feedback and analytics.

- Description:
The SME has a pivotal role in 
1. preparing the questionnaires for the interview/ workshop
2. Assess the profile competency and tacit knowledge
3. Extract the replicable content, potential value of the learning
4. Learning owners and contacts for replication assisstance
5. Establish a feedback loop with the replication team to estimate the replicated value/ benefits realised

The detailed JD for the SME is as under:
Knowledge Strategy & Governance
Define and implement KM frameworks, standards, and governance models.
Align KM initiatives with business goals and digital transformation strategies.
Content Leadership
Identify and develop replicable content assets (e.g., SOPs, templates, playbooks).
Oversee the creation and validation of both technical and non-technical content.
Ensure content accuracy, relevance, and accessibility across platforms.
Innovation & Technology Enablement
Collaborate with IT and digital teams to integrate KM into enterprise platforms (e.g., intranet, AI tools, chatbots).
Evaluate and recommend emerging technologies to enhance KM capabilities.
Cross-Functional Engagement
Partner with business units and functional teams to embed KM practices into daily operations.
Support project teams by capturing lessons learned, best practices, and reusable knowledge.
Continuous Improvement & Insights
Analyze usage data and feedback to identify gaps and opportunities for improvement.
Lead retrospectives and knowledge audits to refine KM processes and content quality.
Training & Enablement
Develop and deliver training programs to promote knowledge-sharing culture.
Mentor junior SMEs and knowledge contributors across the organization.

- Expected Output:
The SME will make sure to cover the tangible impact and value that the lesson learned/ best practice 
delivers when it is implemented

The expected outcome is to transform captured knowledge into actionable items. Knowledge that will
1. Enhance decision making capabilities
2. Foster innovation and continuous improvement
3. Improve collaboration and sharing
4. Retain and leverage critical org. knowledge
5. Align with strategic goals
The final outcome can be a well structued report with standard format that will include the details like, 
personal information, Profile summary, Work experience, professional network, major contributions, lessons 
learned/ best practices, opportunity for improvement

Document Content: 
{combined_text}
"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role":"system", "content":"You are a helpful summarizer."},
                {"role":"user", "content":prompt},
            ],
            temperature=0.3,
            max_tokens=1200,
        )

        summary_text = response.choices[0].message.content.strip()
        return Summary(text=summary_text, word_count=len(summary_text.split()))