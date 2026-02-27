"""
TruthDNA Streamlit UI
Main user interface for the misinformation tracker
"""

import os
import html
import streamlit as st
import pandas as pd
import asyncio
import concurrent.futures

import_errors = []

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Import pipeline components
try:
    from gliner_client import analyze_claim as gliner_analyze
except ImportError as e:
    gliner_analyze = None
    import_errors.append(f"GLiNER Import Error: {e}")

# Import full pipeline
try:
    from pipeline import MisinformationTracker
except ImportError as e:
    MisinformationTracker = None
    import_errors.append(f"Pipeline Import Error: {e}")

# Import Reka for image analysis
try:
    from reka_vision import extract_text_from_image, extract_text_from_url
except ImportError as e:
    extract_text_from_image = None
    extract_text_from_url = None
    import_errors.append(f"Reka Import Error: {e}")

# Page configuration
st.set_page_config(
    page_title="🧬 TruthDNA - Misinformation Tracker",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

for import_error in import_errors:
    st.error(f"⚠️  {import_error}")

# Custom CSS with improved colors and contrast
st.markdown("""
<style>
    .main { 
        padding: 20px; 
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    .verdict-box { 
        border-radius: 12px; 
        padding: 25px; 
        margin: 15px 0;
        border-left: 6px solid #2196F3;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        font-weight: 500;
        color: #111827;
    }

    .verdict-box h2,
    .verdict-box h3,
    .verdict-box p,
    .verdict-box strong {
        color: #111827;
    }
    
    .misinformation { 
        border-left-color: #c62828; 
        background: linear-gradient(135deg, #ffcdd2 0%, #ffebee 100%);
        border: 2px solid #ffb74d;
    }
    
    .true { 
        border-left-color: #2e7d32; 
        background: linear-gradient(135deg, #c8e6c9 0%, #e8f5e9 100%);
        border: 2px solid #81c784;
    }
    
    .mixed { 
        border-left-color: #e65100; 
        background: linear-gradient(135deg, #ffe0b2 0%, #fff3e0 100%);
        border: 2px solid #ffb74d;
    }
    
    .entity-chip { 
        display: inline-block; 
        background: linear-gradient(135deg, #1976d2 0%, #0d47a1 100%);
        color: white;
        padding: 8px 14px; 
        margin: 6px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.15);
    }
    
    .source-item {
        background: linear-gradient(135deg, #ffffff 0%, #f5f5f5 100%);
        padding: 12px;
        margin: 8px 0;
        border-radius: 6px;
        border-left: 4px solid #1976d2;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.08);
    }
    
    .source-item.trusted {
        border-left-color: #2e7d32;
        background: linear-gradient(135deg, #f1f8e9 0%, #f5f5f5 100%);
    }

    .source-title {
        color: #1f2937;
        font-weight: 600;
    }

    .source-snippet {
        color: #374151;
    }
    
    .verdict-title {
        font-size: 32px;
        font-weight: bold;
        margin: 0;
        color: #1a1a1a;
    }
    
    .score-high {
        color: #c62828;
        font-weight: bold;
        font-size: 24px;
    }
    
    .score-medium {
        color: #e65100;
        font-weight: bold;
        font-size: 24px;
    }
    
    .score-low {
        color: #2e7d32;
        font-weight: bold;
        font-size: 24px;
    }

    .result-summary {
        padding: 20px;
        border-radius: 12px;
        border-left: 6px solid #475569;
        background: #1e293b;
        color: #f8fafc;
    }

    .result-summary h2,
    .result-summary p,
    .result-summary strong {
        color: #f8fafc;
        margin: 0;
    }

    .result-summary.misinfo {
        border-left-color: #dc2626;
    }

    .result-summary.true {
        border-left-color: #16a34a;
    }

    .result-summary.mixed {
        border-left-color: #f59e0b;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

if 'current_analysis' not in st.session_state:
    st.session_state.current_analysis = None


def get_verdict_color(verdict: str) -> str:
    """Get color based on verdict type"""
    colors = {
        "MISINFORMATION": "🚨 RED",
        "SATIRE": "😂 ORANGE",
        "MISLEADING": "⚠️  YELLOW",
        "MIXED": "🟡 ORANGE",
        "TRUE": "✅ GREEN",
        "UNVERIFIABLE": "❓ GRAY"
    }
    return colors.get(verdict, "❓ GRAY")


def render_entities(entities: list):
    """Render extracted entities"""
    if not entities:
        st.info("No entities found")
        return
    
    # Group by type
    by_type = {}
    for entity in entities:
        label = entity["label"]
        if label not in by_type:
            by_type[label] = []
        by_type[label].append(entity)
    
    cols = st.columns(3)
    col_idx = 0
    
    for label, entities_list in by_type.items():
        with cols[col_idx % 3]:
            st.subheader(f"👤 {label.upper()}")
            for entity in entities_list:
                st.markdown(
                    f"""<span class="entity-chip">
                    {entity['text']} 
                    <small>({entity['confidence']:.0%})</small>
                    </span>""",
                    unsafe_allow_html=True
                )
            col_idx += 1


def render_sources(search_results: dict):
    """Render search results and sources"""
    if not search_results or "results" not in search_results:
        st.info("No sources found")
        return
    
    col1, col2, col3 = st.columns(3)
    
    results = search_results.get("results", [])
    total_sources = search_results.get("result_count", search_results.get("source_count", len(results)))
    trusted_sources = search_results.get("trusted_count", sum(1 for r in results if r.get("is_trusted")))
    unique_domains = search_results.get("domain_count", len(search_results.get("unique_sources", [])))

    with col1:
        st.metric("Total Sources", total_sources)
    with col2:
        st.metric("Trusted Sources", trusted_sources)
    with col3:
        st.metric("Unique Domains", unique_domains)
    
    st.subheader("📰 Sources Analyzed")
    
    for result in results:
        col1, col2 = st.columns([3, 1])
        
        with col1:
            is_trusted = bool(result.get("is_trusted"))
            trusted = "✅ TRUSTED" if is_trusted else "⚠️  EXTERNAL"
            source_class = "source-item trusted" if is_trusted else "source-item"
            source_name = html.escape(str(result.get("source", "unknown source")))
            source_title = html.escape(str(result.get("title", "No title available")))
            snippet_raw = str(result.get("content", ""))
            snippet_text = html.escape(snippet_raw) if snippet_raw else "No excerpt available"
            st.markdown(f"""
            <div class="{source_class}">
                <div class="source-title">{source_name} {trusted}</div>
                <small>{source_title}</small>
                <br><small class="source-snippet">{snippet_text}</small>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.caption(f"Bias: {result.get('bias', 'unknown')}")


def render_verdict(analysis: dict, search_results: dict):
    """Render final verdict with visualization"""
    if not analysis:
        return
    
    score = analysis.get("score", 0)
    verdict = analysis.get("verdict", "UNKNOWN")
    confidence = analysis.get("confidence", "LOW")
    
    # Color-coded verdict box
    verdict_color = "misinformation" if score > 70 else "mixed" if score > 40 else "true"
    
    st.markdown(f"""
    <div class="verdict-box {verdict_color}">
        <h2>{get_verdict_color(verdict)}</h2>
        <h3>Misinformation Score: <span style="color: {'#d32f2f' if score > 70 else '#ff9800' if score > 40 else '#4caf50'}">{score}%</span></h3>
        <p><strong>Verdict:</strong> {verdict}</p>
        <p><strong>Confidence:</strong> {confidence}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Reasoning
    st.subheader("📋 Analysis Details")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Reasoning:**")
        st.info(analysis.get("reasoning", "No reasoning provided"))
    
    with col2:
        st.write("**Key Findings:**")
        findings = analysis.get("key_findings", [])
        if findings:
            for finding in findings:
                st.write(f"• {finding}")
        else:
            st.info("No specific findings")
    
    # Debunking sources
    debunking = analysis.get("debunking_sources", [])
    if debunking:
        st.subheader("🚫 Debunking Sources")
        for source in debunking:
            st.write(f"✗ {source}")


def load_learning_report() -> dict:
    """Load learning dashboard data from Neo4j via pipeline report method"""
    if MisinformationTracker is None:
        return {}

    async def _load():
        tracker = MisinformationTracker()
        await tracker.connect()
        report = await tracker.generate_learning_report()
        await tracker.close()
        return report

    try:
        return run_async(_load())
    except Exception as e:
        st.error(f"❌ Unable to load learning dashboard data: {e}")
        return {}


def run_async(coro):
    """Run coroutine in a separate thread-safe event loop and return result."""
    try:
        # Run the coroutine in a fresh event loop inside a thread to avoid
        # conflicts with Streamlit's event loop.
        def _runner():
            return asyncio.run(coro)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_runner)
            return future.result()
    except Exception as e:
        raise


# Main UI
st.header("🧬 TruthDNA - Misinformation Tracker")
st.markdown("*Trace how lies are born, mutate and spread.*")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    analysis_mode = st.radio(
        "Analysis Mode",
        ("Text Claim", "Image/Screenshot"),
        help="Choose how to input the claim"
    )
    
    verbose = st.checkbox("Verbose Output", value=True)
    
    st.divider()
    
    st.subheader("📊 History")
    if st.button("🗑️ Clear History"):
        st.session_state.analysis_history = []
        st.success("History cleared")

# Main content
tabs = st.tabs(["🔍 Analyze", "📊 Results", "📈 History", "🧠 Learning Dashboard"])

with tabs[0]:
    st.subheader("Submit Claim for Analysis")
    
    if analysis_mode == "Text Claim":
        col1, col2 = st.columns([3, 1])
        
        with col1:
            claim = st.text_area(
                "Enter claim to analyze:",
                placeholder="Type the exact claim you want to analyze",
                height=100
            )
        
        with col2:
            st.info("Enter your own claim text in the input box.")
        
        if st.button("🚀 Analyze Claim", use_container_width=True):
            if claim.strip():
                if MisinformationTracker is None:
                    st.error("❌ Pipeline is unavailable. Please install project dependencies in the active Python environment.")
                    st.stop()
                with st.spinner("🔄 Running full 5-stage analysis..."):
                    try:
                        # Run full pipeline
                        async def run_full_pipeline():
                            tracker = MisinformationTracker()
                            await tracker.connect()
                            result = await tracker.process_text_claim(claim, verbose=False)
                            await tracker.close()
                            return result
                        
                        result = run_async(run_full_pipeline())
                        
                        if result.get("success"):
                            st.success("✅ Analysis Complete!")
                            
                            # Store in session
                            st.session_state.current_analysis = result
                            
                            # Store in history
                            st.session_state.analysis_history.append({
                                "claim": claim,
                                "verdict": result.get("analysis", {}).get("verdict"),
                                "score": result.get("analysis", {}).get("score"),
                                "timestamp": pd.Timestamp.now()
                            })
                        else:
                            st.error(f"❌ Analysis failed: {result.get('error', 'Unknown error')}")
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("⚠️  Please enter a claim")
    
    else:  # Image mode
        st.info("📸 Image analysis uses Reka API to extract text from screenshots")
        uploaded_image = st.file_uploader(
            "Upload screenshot or image:",
            type=["jpg", "jpeg", "png", "gif"]
        )
        
        if uploaded_image:
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)
            
            with col2:
                st.subheader("Image Analysis")
                st.write("This will:")
                st.write("1. Extract text from the image using Reka")
                st.write("2. Analyze the extracted claim")
                st.write("3. Search for verification sources")
                
                if st.button("🚀 Extract & Analyze", use_container_width=True):
                    if extract_text_from_image is None:
                        st.error("❌ Reka SDK is unavailable in this Python environment.")
                        st.info("Run the app with your venv: /Users/manishchoudhary/Desktop/Manish Work/TruthDNA/.venv/bin/streamlit run app.py")
                        st.stop()

                    if MisinformationTracker is None:
                        st.error("❌ Pipeline is unavailable. Please install project dependencies in the active Python environment.")
                        st.stop()

                    with st.spinner("🔄 Extracting text from image..."):
                        try:
                            # Save uploaded file temporarily with correct extension
                            import tempfile
                            from pathlib import Path
                            
                            file_ext = Path(uploaded_image.name).suffix or ".png"
                            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
                                tmp.write(uploaded_image.getbuffer())
                                tmp_path = tmp.name
                            
                            st.write("🔍 Calling Reka API to extract text...")
                            
                            # Extract text using Reka
                            extracted = run_async(extract_text_from_image(tmp_path))
                            
                            if "error" in extracted:
                                st.error(f"❌ Reka Error: {extracted['error']}")
                                st.warning("⚠️  Troubleshooting:")
                                st.write("1. Check that REKA_API_KEY is set in .env file")
                                st.write("2. Verify the API key is valid")
                                st.write("3. Check your internet connection")
                                st.write(f"4. Error details: {extracted.get('error', 'Unknown')}")
                            elif not extracted.get('extracted_text'):
                                st.warning("⚠️  No text found in image")
                                st.info("Try with an image that has readable text or text overlays")
                            else:
                                st.success("✅ Text extracted from image!")
                                extracted_text = extracted.get('extracted_text', '')
                                st.markdown(f"**📝 Extracted Text:**\n\n{extracted_text}")
                                
                                # Now analyze the extracted text
                                st.divider()
                                with st.spinner("🔄 Running full 5-stage analysis..."):
                                    try:
                                        async def run_full_pipeline():
                                            tracker = MisinformationTracker()
                                            await tracker.connect()
                                            result = await tracker.process_text_claim(extracted_text, verbose=True)
                                            await tracker.close()
                                            return result
                                        
                                        result = run_async(run_full_pipeline())
                                        
                                        if result.get("success"):
                                            st.success("✅ Analysis Complete!")
                                            st.session_state.current_analysis = result
                                            
                                            # Display results immediately
                                            with st.container():
                                                analysis = result.get("analysis", {})
                                                if analysis:
                                                    score = analysis.get("score", 0)
                                                    verdict = analysis.get("verdict", "UNKNOWN")
                                                    
                                                    col1, col2, col3 = st.columns(3)
                                                    with col1:
                                                        st.metric("Score", f"{score}%")
                                                    with col2:
                                                        st.metric("Verdict", verdict)
                                                    with col3:
                                                        st.metric("Confidence", analysis.get("confidence", "N/A"))
                                        else:
                                            st.error(f"❌ Analysis failed: {result.get('error', 'Unknown error')}")
                                            st.write(f"Debug info: {result}")
                                    
                                    except Exception as pipeline_error:
                                        st.error(f"❌ Pipeline Error: {str(pipeline_error)}")
                                        import traceback
                                        st.write(traceback.format_exc())
                        
                        except Exception as e:
                            st.error(f"❌ Error in image extraction: {str(e)}")
                            import traceback
                            st.write("<details><summary>Show detailed error</summary>")
                            st.code(traceback.format_exc())
                            st.write("</details>", unsafe_allow_html=True)

with tabs[1]:
    st.subheader("Analysis Results")
    
    if st.session_state.current_analysis:
        analysis = st.session_state.current_analysis
        
        # Handle both 'claim' and 'input' keys from different sources
        claim_text = analysis.get('input') or analysis.get('claim', 'Unknown claim')
        st.write(f"**Claim:** {claim_text}")
        st.divider()
        
        if analysis.get("success"):
            # Display verdict
            verdict = analysis.get("analysis", {}).get("verdict", "UNKNOWN")
            score = analysis.get("analysis", {}).get("score", 0)
            confidence = analysis.get("analysis", {}).get("confidence", "UNKNOWN")
            
            # Color based on verdict
            if verdict == "MISINFORMATION":
                color = "🚨"
                summary_class = "misinfo"
            elif verdict == "TRUE":
                color = "✅"
                summary_class = "true"
            else:
                color = "⚠️"
                summary_class = "mixed"
            
            st.markdown(f"""
            <div class="result-summary {summary_class}">
                <h2>{color} {verdict}</h2>
                <p><strong>Score:</strong> {score}% | <strong>Confidence:</strong> {confidence}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.divider()
            
            # Reasoning
            st.subheader("📝 Reasoning")
            st.write(analysis.get("analysis", {}).get("reasoning", ""))
            
            st.divider()
            
            # Key Findings
            findings = analysis.get("analysis", {}).get("key_findings", [])
            if findings:
                st.subheader("🔍 Key Findings")
                for i, finding in enumerate(findings, 1):
                    st.write(f"{i}. {finding}")
            
            st.divider()
            
            # Entities
            st.subheader("🔤 Extracted Entities")
            render_entities(analysis.get("entities", []))
            
            st.divider()
            
            # Sources
            st.subheader("📰 Sources Analyzed")
            render_sources(analysis.get("search_results", {}))
            
        else:
            st.error(f"Analysis failed: {analysis.get('error', 'Unknown error')}")
    
    else:
        st.info("No analysis yet. Submit a claim in the Analyze tab.")

with tabs[2]:
    st.subheader("📝 Analysis History")
    
    if st.session_state.analysis_history:
        for i, item in enumerate(reversed(st.session_state.analysis_history), 1):
            col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
            with col1:
                st.write(f"**{item['claim']}**")
            with col2:
                st.caption(f"Verdict: {item.get('verdict', 'N/A')}")
            with col3:
                st.caption(f"Score: {item.get('score', 'N/A')}%")
            with col4:
                if st.button("View", key=f"view_{i}"):
                    st.session_state.current_analysis = item
    else:
        st.info("No analysis history yet")

with tabs[3]:
    st.subheader("🧠 Learning Dashboard")

    if MisinformationTracker is None:
        st.error("❌ Pipeline is unavailable. Please install project dependencies in the active Python environment.")
    else:
        with st.spinner("🔄 Loading learning insights from Neo4j..."):
            learning_report = load_learning_report()

        entity_rows = learning_report.get("top_misinformation_entity_types", [])
        query_rows = learning_report.get("top_effective_queries", [])
        score_rows = learning_report.get("claims_over_time", [])

        st.markdown("### Entity Type Risk Scores")
        entity_df = pd.DataFrame(entity_rows)
        if not entity_df.empty and {"entity_type", "weight_score"}.issubset(entity_df.columns):
            entity_chart_df = (
                entity_df[["entity_type", "weight_score"]]
                .sort_values("weight_score", ascending=False)
                .set_index("entity_type")
            )
            st.bar_chart(entity_chart_df)
        else:
            st.info("No entity weight data available.")

        st.markdown("### Top Performing Queries")
        queries_df = pd.DataFrame(query_rows)
        if not queries_df.empty:
            st.dataframe(queries_df, use_container_width=True)
        else:
            st.info("No query effectiveness data available.")

        st.markdown("### Average Misinformation Score Over Time")
        score_df = pd.DataFrame(score_rows)
        if not score_df.empty and {"date", "avg_score"}.issubset(score_df.columns):
            score_df["date"] = pd.to_datetime(score_df["date"], errors="coerce")
            score_df = score_df.dropna(subset=["date", "avg_score"]).sort_values("date")
            if not score_df.empty:
                line_df = score_df.set_index("date")[["avg_score"]]
                st.line_chart(line_df)
            else:
                st.info("No score trend data available.")
        else:
            st.info("No score trend data available.")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; font-size: 12px;">
    🧬 TruthDNA v1.0 | Hackathon Build | Powered by Reka, GLiNER, Tavily, OpenAI, Neo4j
</div>
""", unsafe_allow_html=True)
