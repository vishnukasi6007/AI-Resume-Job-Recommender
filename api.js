const API_BASE = 'http://127.0.0.1:8000/api/v1';

class ApiClient {
    /**
     * Upload and parse resume
     * @param {File} file - PDF or DOCX file
     * @returns {Promise<Object>} ResumeUploadResponse
     */
    static async uploadResume(file) {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_BASE}/resumes/upload`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to upload resume');
        }

        return response.json();
    }

    /**
     * Get Job Recommendations
     * @param {Object} profile - Extracted candidate profile
     * @returns {Promise<Object>} RecommendationResult
     */
    static async getRecommendations(profile) {
      const response = await fetch(`${API_BASE}/recommend`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                profile: profile,
                top_k: 3,
                min_score_threshold: 0.1
            }),
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to get recommendations');
        }

        return response.json();
    }

    /**
     * Get ATS Match for a specific role
     * @param {Object} profile - Extracted candidate profile
     * @param {String} jobRoleTitle - Target role title to fetch definition from backend, or a raw job description
     * @returns {Promise<Object>} JobMatchResult
     */
    static async getAtsMatch(profile, jobRoleDescription) {
        const response = await fetch(`${API_BASE}/matching/match`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                resume: profile,
                job_description: jobRoleDescription,
                weights: {
                    skill_weight: 0.45,
                    text_sim_weight: 0.15,
                    experience_weight: 0.25,
                    education_weight: 0.15
                }
            }),
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to get ATS match');
        }

        return response.json();
    }
}
