// Application State
let currentFile = null;
let currentProfile = null;
let currentRecommendations = [];

// DOM Elements
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('resume-upload');
const fileInfo = document.getElementById('file-info');
const fileName = document.getElementById('file-name');
const analyzeBtn = document.getElementById('analyze-btn');
const loadingState = document.getElementById('loading-state');
const errorMessage = document.getElementById('error-message');

const uploadSection = document.getElementById('upload-section');
const dashboardSection = document.getElementById('dashboard-section');

// --- Event Listeners ---

// File selection
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

// Drag and drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
});
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

function handleFileSelect(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    if (ext !== 'pdf' && ext !== 'docx') {
        showError('Only PDF and DOCX files are supported.');
        return;
    }
    currentFile = file;
    fileName.textContent = file.name;
    dropZone.classList.add('hidden');
    fileInfo.classList.remove('hidden');
    hideError();
}

function clearFile() {
    currentFile = null;
    fileInput.value = '';
    dropZone.classList.remove('hidden');
    fileInfo.classList.add('hidden');
    hideError();
}

function showError(msg) {
    errorMessage.textContent = msg;
    errorMessage.classList.remove('hidden');
}
function hideError() {
    errorMessage.classList.add('hidden');
}

function resetApp() {
    clearFile();
    uploadSection.classList.add('active-section');
    uploadSection.classList.remove('hidden');
    dashboardSection.classList.add('hidden');
    dashboardSection.classList.remove('active-section');
    document.getElementById('ats-section').classList.add('hidden');
}

// --- Main Logic ---

async function analyzeResume() {
    if (!currentFile) return;

    // Show loading
    analyzeBtn.classList.add('hidden');
    loadingState.classList.remove('hidden');
    hideError();

    try {
        // 1. Upload & Parse
        const uploadResult = await ApiClient.uploadResume(currentFile);
        currentProfile = uploadResult.profile;

        // Populate Dashboard UI
        populateDashboard(currentProfile);

        // Transition to dashboard
        uploadSection.classList.remove('active-section');
        uploadSection.classList.add('hidden');
        dashboardSection.classList.remove('hidden');
        dashboardSection.classList.add('active-section');

        // 2. Fetch Recommendations
     const recResult = await ApiClient.getRecommendations(currentProfile);

     console.log("RECOMMENDATION API RESULT:", recResult);

     currentRecommendations = recResult.recommendations;

     console.log("RECOMMENDATIONS:", currentRecommendations);

     populateRecommendations(currentRecommendations);

    } catch (error) {
        console.error(error);
        showError(error.message);
    } finally {
        analyzeBtn.classList.remove('hidden');
        loadingState.classList.add('hidden');
    }
}

function populateDashboard(profile) {
    // Basic Info
    const name = profile.name || 'Unknown Candidate';
    document.getElementById('candidate-name').textContent = name;
    
    // Initials
    const initials = name.split(' ').map(n => n[0]).join('').substring(0, 2).toUpperCase() || '?';
    document.getElementById('candidate-initials').textContent = initials;

    // Contact Info
    const email = profile.email;
    const phone = profile.phone;
    let contactStr = [];
    if (email) contactStr.push(email);
    if (phone) contactStr.push(phone);
    document.getElementById('candidate-contact').textContent = contactStr.join(' • ');

    // Summary
    document.getElementById('candidate-summary').textContent = profile.summary || 'No summary extracted.';

    // Skills
    const skillsContainer = document.getElementById('skills-container');
    skillsContainer.innerHTML = '';
    
    const skillsObj = profile.skills || {};
    // Iterate over the keys of CategorizedSkills schema
    const categories = ['languages', 'frameworks_libraries', 'databases', 'cloud_devops', 'core_cs_ai', 'soft_skills'];
    for (const category of categories) {
        const skills = skillsObj[category];
        if (skills && skills.length > 0) {
            const catDiv = document.createElement('div');
            const title = document.createElement('div');
            title.className = 'skill-category-title';
            title.textContent = category.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            
            const tagsDiv = document.createElement('div');
            tagsDiv.className = 'skill-tags';
            
            skills.forEach(skill => {
                const span = document.createElement('span');
                span.className = 'tag';
                span.textContent = skill;
                tagsDiv.appendChild(span);
            });
            
            catDiv.appendChild(title);
            catDiv.appendChild(tagsDiv);
            skillsContainer.appendChild(catDiv);
        }
    }

    // Experience & Education Timeline
    const timeline = document.getElementById('experience-timeline');
    timeline.innerHTML = '';
    
    const experiences = profile.experience || [];
    experiences.forEach(exp => {
        const item = document.createElement('div');
        item.className = 'timeline-item';
        item.innerHTML = `
            <div class="timeline-title">${exp.title || 'Role'} at ${exp.company || 'Company'}</div>
            <div class="timeline-subtitle">${exp.duration || 'Duration unknown'}</div>
            <p class="text-sm mt-2 text-gray">${exp.description ? exp.description.substring(0, 100) + '...' : ''}</p>
        `;
        timeline.appendChild(item);
    });

    const education = profile.education || [];
    education.forEach(edu => {
        const item = document.createElement('div');
        item.className = 'timeline-item';
        item.innerHTML = `
            <div class="timeline-title">${edu.degree || 'Degree'} - ${edu.institution || 'Institution'}</div>
            <div class="timeline-subtitle">${edu.year || ''} ${edu.grade ? '| Grade: ' + edu.grade : ''}</div>
        `;
        timeline.appendChild(item);
    });
}

function populateRecommendations(recommendations) {
    const container = document.getElementById('recommendations-container');
    container.innerHTML = '';

    if (!recommendations || recommendations.length === 0) {
        container.innerHTML = '<p class="text-gray">No recommendations found.</p>';
        return;
    }

    recommendations.forEach((rec, index) => {
        const role = rec;
        const rawScore = rec.fit_score || 0;
        const score = Number(rawScore.toFixed(1));
        const card = document.createElement('div');
        card.className = 'role-card';
        card.innerHTML = `
            <div>
                <h4 style="margin-bottom: 0.25rem;">${role?.title || 'Unknown Role'}</h4>
                <p class="text-sm text-gray">${role?.category || 'General'}</p>
            </div>
            <div class="role-score">${score}%</div>
        `;
        
        card.addEventListener('click', () => analyzeAtsMatch(rec));
        container.appendChild(card);
    });
}

async function analyzeAtsMatch(recommendation) {
    const atsSection = document.getElementById('ats-section');
    atsSection.classList.remove('hidden');
    atsSection.scrollIntoView({ behavior: 'smooth' });
    
    const roleTitle = recommendation.title;
    document.getElementById('ats-role-title').textContent = roleTitle;
    
    // Simulate loading state in ATS section
    document.getElementById('score-text').textContent = '...';
    document.getElementById('score-path').setAttribute('stroke-dasharray', '0, 100');
    
    try {
        // We simulate a JD by concatenating role title, description, and required skills for the matching engine
        const simulatedJd = `${roleTitle}
        ${recommendation.description || ''}
        Required Skills: ${(recommendation.required_skills || []).join(', ')}
        Preferred Skills: ${(recommendation.preferred_skills || []).join(', ')}`;
        
        const matchResult = await ApiClient.getAtsMatch(currentProfile, simulatedJd);
        
        // Update Score Circular Progress
        const scorePct = Math.round(matchResult.overall_match_score);
        document.getElementById('score-text').textContent = `${scorePct}%`;
        document.getElementById('score-path').setAttribute('stroke-dasharray', `${scorePct}, 100`);
        
        // Set colors based on tier
        const circle = document.getElementById('score-path');
        circle.className = 'circle';
        const tierBadge = document.getElementById('match-tier');
        tierBadge.textContent = matchResult.match_tier;
        tierBadge.className = 'tier-badge';
        
        if (scorePct >= 75) {
            circle.classList.add('high');
            tierBadge.classList.add('high');
        } else if (scorePct >= 50) {
            circle.classList.add('medium');
            tierBadge.classList.add('medium');
        } else {
            circle.classList.add('low');
            tierBadge.classList.add('low');
        }

        // Skills
        const matchTags = document.getElementById('matching-skills');
        matchTags.innerHTML = '';
        (matchResult.matched_skills || []).forEach(s => {
            matchTags.innerHTML += `<span class="tag match">${s}</span>`;
        });
        if (!matchResult.matched_skills || matchResult.matched_skills.length === 0) {
            matchTags.innerHTML = '<span class="text-sm text-gray">None</span>';
        }

        const missingTags = document.getElementById('missing-skills');
        missingTags.innerHTML = '';
        const missingSkillsToDisplay = matchResult.missing_skills || matchResult.missing_required_skills || [];
        missingSkillsToDisplay.forEach(s => {
            missingTags.innerHTML += `<span class="tag missing">${s}</span>`;
        });
        if (missingSkillsToDisplay.length === 0) {
            missingTags.innerHTML = '<span class="text-sm text-gray">None</span>';
        }
        
        // Reasoning
        const strengths = (matchResult.strengths || []).join('. ');
        const gaps = (matchResult.gaps || []).join('. ');
        document.getElementById('match-reasoning').innerHTML = `
            <strong>Strengths:</strong> ${strengths || 'None identified.'}<br/><br/>
            <strong>Areas for Improvement:</strong> ${gaps || 'None identified.'}
        `;
        
    } catch (error) {
        console.error("ATS Match Error:", error);
        document.getElementById('match-reasoning').textContent = 'Error calculating ATS match. ' + error.message;
    }
}
