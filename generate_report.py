"""
Generate PDF Report for Computer Vision Project
Harris Corner Detector vs SIFT Keypoint Detector Comparison
"""

import os
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, 
    PageBreak, Table, TableStyle, ListFlowable, ListItem
)
from reportlab.lib import colors


def create_styles():
    """Create custom styles for the report."""
    styles = getSampleStyleSheet()
    
    # Title style
    styles.add(ParagraphStyle(
        name='MainTitle',
        parent=styles['Title'],
        fontSize=24,
        spaceAfter=30,
        alignment=TA_CENTER
    ))
    
    # Subtitle style
    styles.add(ParagraphStyle(
        name='Subtitle',
        parent=styles['Normal'],
        fontSize=14,
        spaceAfter=20,
        alignment=TA_CENTER,
        textColor=colors.grey
    ))
    
    # Section heading
    styles.add(ParagraphStyle(
        name='SectionHeading',
        parent=styles['Heading1'],
        fontSize=16,
        spaceBefore=20,
        spaceAfter=12,
        textColor=colors.darkblue
    ))
    
    # Subsection heading
    styles.add(ParagraphStyle(
        name='SubsectionHeading',
        parent=styles['Heading2'],
        fontSize=13,
        spaceBefore=15,
        spaceAfter=8,
        textColor=colors.darkblue
    ))
    
    # Body text - modify existing instead of adding new
    styles['BodyText'].fontSize = 11
    styles['BodyText'].spaceAfter = 10
    styles['BodyText'].alignment = TA_JUSTIFY
    styles['BodyText'].leading = 14
    
    # Caption style
    styles.add(ParagraphStyle(
        name='Caption',
        parent=styles['Normal'],
        fontSize=9,
        spaceAfter=15,
        alignment=TA_CENTER,
        textColor=colors.grey,
        leading=11
    ))
    
    return styles
    """Create custom styles for the report."""
    styles = getSampleStyleSheet()
    
    # Title style
    styles.add(ParagraphStyle(
        name='MainTitle',
        parent=styles['Title'],
        fontSize=24,
        spaceAfter=30,
        alignment=TA_CENTER
    ))
    
    # Subtitle style
    styles.add(ParagraphStyle(
        name='Subtitle',
        parent=styles['Normal'],
        fontSize=14,
        spaceAfter=20,
        alignment=TA_CENTER,
        textColor=colors.grey
    ))
    
    # Section heading
    styles.add(ParagraphStyle(
        name='SectionHeading',
        parent=styles['Heading1'],
        fontSize=16,
        spaceBefore=20,
        spaceAfter=12,
        textColor=colors.darkblue
    ))
    
    # Subsection heading
    styles.add(ParagraphStyle(
        name='SubsectionHeading',
        parent=styles['Heading2'],
        fontSize=13,
        spaceBefore=15,
        spaceAfter=8,
        textColor=colors.darkblue
    ))
    
    # Body text
    styles.add(ParagraphStyle(
        name='BodyText',
        parent=styles['Normal'],
        fontSize=11,
        spaceAfter=10,
        alignment=TA_JUSTIFY,
        leading=14
    ))
    
    # Caption style
    styles.add(ParagraphStyle(
        name='Caption',
        parent=styles['Normal'],
        fontSize=9,
        spaceAfter=15,
        alignment=TA_CENTER,
        textColor=colors.grey,
        leading=11
    ))
    
    return styles


def add_image_if_exists(story, image_path, width, caption, styles):
    """Add an image to the story if it exists."""
    if os.path.exists(image_path):
        try:
            img = Image(image_path)
            # Get original dimensions
            orig_width, orig_height = img.drawWidth, img.drawHeight
            # Calculate aspect ratio
            aspect = orig_height / orig_width
            # Set width and calculate proportional height
            img.drawWidth = width
            img.drawHeight = width * aspect
            # If height is too large, constrain by height instead
            max_height = 4.5 * inch
            if img.drawHeight > max_height:
                img.drawHeight = max_height
                img.drawWidth = max_height / aspect
            img.hAlign = 'CENTER'
            story.append(img)
            story.append(Paragraph(caption, styles['Caption']))
            return True
        except Exception as e:
            story.append(Paragraph(f"[Error loading image: {image_path}]", styles['Caption']))
            return False
    else:
        story.append(Paragraph(f"[Image not found: {image_path}]", styles['Caption']))
        return False
    """Add an image to the story if it exists."""
    if os.path.exists(image_path):
        img = Image(image_path, width=width)
        img.hAlign = 'CENTER'
        story.append(img)
        story.append(Paragraph(caption, styles['Caption']))
        return True
    else:
        story.append(Paragraph(f"[Image not found: {image_path}]", styles['Caption']))
        return False


def generate_report(results_dir: str = 'results', output_file: str = 'CV_Project_Report.pdf'):
    """Generate the complete PDF report."""
    
    doc = SimpleDocTemplate(
        output_file,
        pagesize=A4,
        rightMargin=0.75*inch,
        leftMargin=0.75*inch,
        topMargin=0.75*inch,
        bottomMargin=0.75*inch
    )
    
    styles = create_styles()
    story = []
    
    # ===== TITLE PAGE =====
    story.append(Spacer(1, 2*inch))
    story.append(Paragraph(
        "Comparative Evaluation of Harris Corner Detector<br/>and SIFT Keypoint Detector",
        styles['MainTitle']
    ))
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph(
        "Computer Vision Project Report",
        styles['Subtitle']
    ))
    story.append(Spacer(1, 1*inch))
    

    story.append(Paragraph("Ziad Khaled — ID: 19002225", styles['BodyText']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph("Omar Waleed — ID: 19002177", styles['BodyText']))
    story.append(PageBreak())
    
    # ===== TABLE OF CONTENTS =====
    story.append(Paragraph("Table of Contents", styles['SectionHeading']))
    story.append(Spacer(1, 0.2*inch))
    
    toc_items = [
        "1. Introduction",
        "2. Summary of Techniques",
        "    2.1 Harris Corner Detector",
        "    2.2 SIFT Keypoint Detector",
        "3. Dataset Description",
        "4. Experiment Design",
        "    4.1 Parameter Study",
        "    4.2 Robustness Analysis",
        "    4.3 Distribution Analysis",
        "    4.4 Keypoint Matching",
        "5. Results and Discussion",
        "    5.1 Keypoint Count Comparison",
        "    5.2 Robustness Analysis Results",
        "    5.3 Distribution Analysis Results",
        "    5.4 Matching Analysis Results",
        "6. Conclusion"
    ]
    
    for item in toc_items:
        story.append(Paragraph(item, styles['BodyText']))
    
    story.append(PageBreak())
    
    # ===== 1. INTRODUCTION =====
    story.append(Paragraph("1. Introduction", styles['SectionHeading']))
    
    intro_text = """
    Feature detection is a fundamental task in computer vision, enabling applications such as 
    image matching, object recognition, 3D reconstruction, and visual odometry. The quality of 
    detected keypoints directly impacts the performance of these downstream tasks. This project 
    presents a controlled and systematic comparison between two widely-used keypoint detection 
    algorithms: the Harris Corner Detector and the Scale-Invariant Feature Transform (SIFT) 
    Keypoint Detector.
    
    The primary objectives of this study are to: (1) implement the Harris corner detector from 
    scratch to understand its underlying principles, (2) utilize OpenCV's SIFT implementation 
    for scale-space keypoint detection, (3) evaluate both detectors under various image 
    transformations including scale changes, rotation, blur, noise, and illumination variations, 
    and (4) provide quantitative metrics comparing keypoint count, matching performance, and 
    spatial distribution.
    """
    story.append(Paragraph(intro_text, styles['BodyText']))
    story.append(Spacer(1, 0.2*inch))
    
    # ===== 2. SUMMARY OF TECHNIQUES =====
    story.append(Paragraph("2. Summary of Techniques", styles['SectionHeading']))
    
    # 2.1 Harris Corner Detector
    story.append(Paragraph("2.1 Harris Corner Detector", styles['SubsectionHeading']))
    
    harris_text = """
    The Harris Corner Detector, introduced by Chris Harris and Mike Stephens in 1988, identifies 
    corners by analyzing the local auto-correlation function of an image. The algorithm operates 
    through the following steps:
    
    <b>Step 1: Gradient Computation</b> - Image gradients Ix and Iy are computed using Sobel 
    operators in the x and y directions respectively.
    
    <b>Step 2: Second-Moment Matrix (Structure Tensor)</b> - For each pixel, the second-moment 
    matrix M is constructed from the gradient products: M = [[Ixx, Ixy], [Ixy, Iyy]], where these 
    products are smoothed with a Gaussian window to aggregate local information.
    
    <b>Step 3: Harris Response</b> - The corner response R is computed as: R = det(M) - k·trace(M)², 
    where k is typically set between 0.04 and 0.06. High positive values of R indicate corners, 
    values near zero indicate flat regions, and negative values indicate edges.
    
    <b>Step 4: Non-Maximum Suppression</b> - Local maxima of R are retained while suppressing 
    non-maximum values to obtain precise corner locations.
    
    <b>Step 5: Thresholding</b> - Points with response above a threshold are selected as final 
    corner keypoints.
    
    Key characteristics of Harris detector: computationally efficient, rotation invariant, but 
    NOT scale invariant (corners detected at one scale may not be detected at another).
    """
    story.append(Paragraph(harris_text, styles['BodyText']))
    
    # Add Harris intermediates image
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task1', 'building_1_harris_intermediates.png'),
        6*inch,
        "Figure 1: Harris Corner Detection Pipeline - Intermediate results showing gradients, "
        "structure tensor components, Harris response, and final corner detection.",
        styles
    )
    
    # 2.2 SIFT Detector
    story.append(Paragraph("2.2 SIFT Keypoint Detector", styles['SubsectionHeading']))
    
    sift_text = """
    The Scale-Invariant Feature Transform (SIFT), developed by David Lowe in 1999 and refined 
    in 2004, detects keypoints that are invariant to scale, rotation, and partially invariant 
    to illumination and viewpoint changes. The detection process involves:
    
    <b>Scale-Space Construction</b> - A scale-space pyramid is built by progressively blurring 
    the image with Gaussian filters at different scales (σ values). Multiple octaves are created 
    by downsampling.
    
    <b>Difference of Gaussians (DoG)</b> - Adjacent Gaussian-blurred images are subtracted to 
    create DoG images, which approximate the scale-normalized Laplacian of Gaussian (LoG) and 
    efficiently detect blob-like structures.
    
    <b>Keypoint Localization</b> - Local extrema (minima and maxima) are detected by comparing 
    each pixel with its 26 neighbors in 3×3×3 regions across scale and space. Sub-pixel and 
    sub-scale precision is achieved through quadratic interpolation.
    
    <b>Orientation Assignment</b> - A dominant orientation is assigned to each keypoint based 
    on local gradient directions, enabling rotation invariance.
    
    <b>Descriptor Generation</b> - A 128-dimensional descriptor is computed from gradient 
    histograms in 16 sub-regions around the keypoint, providing distinctive and robust matching.
    
    Key characteristics: scale and rotation invariant, produces rich descriptors for matching, 
    but computationally more expensive than Harris.
    """
    story.append(Paragraph(sift_text, styles['BodyText']))
    
    # Add SIFT properties image
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task2', 'building_1_sift_properties.png'),
        6*inch,
        "Figure 2: SIFT Keypoint Properties - Distribution of scale, orientation, and response "
        "values for detected keypoints.",
        styles
    )
    
    story.append(PageBreak())
    
    # ===== 3. DATASET DESCRIPTION =====
    story.append(Paragraph("3. Dataset Description", styles['SectionHeading']))
    
    dataset_text = """
    The evaluation was conducted on a dataset of 5 images featuring architectural scenes with 
    rich corner and edge content. These images were selected to provide diverse feature 
    distributions and varying levels of complexity. The dataset includes:
    """
    story.append(Paragraph(dataset_text, styles['BodyText']))
    
    # Dataset table
    dataset_data = [
        ['Image Name', 'Resolution', 'Description'],
        ['building_1', '1586 × 1187', 'Architectural scene with geometric features'],
        ['building_2', '1067 × 1600', 'Building facade with varied textures'],
        ['building_3', '1200 × 1600', 'Structural elements with clear corners'],
        ['roma_1', '1600 × 1200', 'Urban scene with architectural details'],
        ['roma_2', '2304 × 1728', 'Large-scale urban architecture']
    ]
    
    dataset_table = Table(dataset_data, colWidths=[1.5*inch, 1.2*inch, 3*inch])
    dataset_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(dataset_table)
    story.append(Paragraph("Table 1: Dataset images used for evaluation.", styles['Caption']))
    
    dataset_text2 = """
    All images are in JPEG format and contain sufficient texture and structural elements for 
    meaningful keypoint detection. The varying resolutions allow assessment of detector 
    performance across different image sizes.
    """
    story.append(Paragraph(dataset_text2, styles['BodyText']))
    
    # ===== 4. EXPERIMENT DESIGN =====
    story.append(Paragraph("4. Experiment Design", styles['SectionHeading']))
    
    experiment_intro = """
    The experimental evaluation comprises four main components: parameter study for Harris 
    detector, robustness analysis under image transformations, spatial distribution analysis, 
    and keypoint matching evaluation.
    """
    story.append(Paragraph(experiment_intro, styles['BodyText']))
    
    # 4.1 Parameter Study
    story.append(Paragraph("4.1 Parameter Study (Harris)", styles['SubsectionHeading']))
    
    param_text = """
    The Harris detector was analyzed with varying parameters to understand their effects on 
    detection performance:
    
    • <b>k parameter</b>: Values tested: 0.02, 0.04, 0.06, 0.08. Controls the sensitivity of 
    corner detection. Lower values detect more corners but may include false positives.
    
    • <b>Threshold ratio</b>: Values tested: 0.001, 0.01, 0.05, 0.1. Determines the minimum 
    response value for a pixel to be considered a corner.
    
    • <b>Window size</b>: Values tested: 3, 5, 7, 9. Size of the Gaussian window for computing 
    the structure tensor. Larger windows provide more smoothing.
    """
    story.append(Paragraph(param_text, styles['BodyText']))
    
    # Add parameter study image
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task1', 'harris_parameter_study.png'),
        5.5*inch,
        "Figure 3: Effect of Harris parameters on keypoint count.",
        styles
    )
    
    # 4.2 Robustness Analysis
    story.append(Paragraph("4.2 Robustness Analysis", styles['SubsectionHeading']))
    
    robust_text = """
    Both detectors were evaluated under five types of image transformations to assess their 
    robustness:
    """
    story.append(Paragraph(robust_text, styles['BodyText']))
    
    transform_data = [
        ['Transformation', 'Levels Tested', 'Purpose'],
        ['Scale', '0.5×, 0.75×, 1.0×, 1.5×, 2.0×', 'Test scale invariance'],
        ['Rotation', '0°, 30°, 60°, 90°, 120°, 150°', 'Test rotation invariance'],
        ['Gaussian Blur', 'σ = 0, 1, 2, 3, 4', 'Test blur robustness'],
        ['Gaussian Noise', '0%, 5%, 10%, 15%, 20%', 'Test noise robustness'],
        ['Illumination', '0.5×, 0.75×, 1.0×, 1.25×, 1.5×', 'Test brightness invariance']
    ]
    
    transform_table = Table(transform_data, colWidths=[1.3*inch, 2*inch, 2*inch])
    transform_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
    ]))
    story.append(transform_table)
    story.append(Paragraph("Table 2: Transformations applied for robustness analysis.", styles['Caption']))
    
    # 4.3 Distribution Analysis
    story.append(Paragraph("4.3 Distribution Analysis", styles['SubsectionHeading']))
    
    dist_text = """
    Spatial distribution analysis examines where keypoints are located in the image:
    
    • <b>Coverage</b>: Percentage of image grid cells (10×10) containing at least one keypoint. 
    Higher coverage indicates more uniform distribution.
    
    • <b>Spread</b>: Standard deviation of keypoint coordinates, measuring how dispersed 
    keypoints are from the centroid.
    
    • <b>Quadrant Distribution</b>: Percentage of keypoints in each image quadrant 
    (Top-Left, Top-Right, Bottom-Left, Bottom-Right).
    """
    story.append(Paragraph(dist_text, styles['BodyText']))
    
    # 4.4 Keypoint Matching
    story.append(Paragraph("4.4 Keypoint Matching", styles['SubsectionHeading']))
    
    match_text = """
    Keypoint matching evaluates how well keypoints can be re-identified after image 
    transformations:
    
    • <b>Descriptor Computation</b>: SIFT descriptors (128-dimensional) are computed for both 
    Harris and SIFT keypoints. For Harris, descriptors are computed at the detected corner 
    locations.
    
    • <b>Matching Algorithm</b>: FLANN-based matcher with k-nearest neighbors (k=2) is used.
    
    • <b>Ratio Test</b>: Lowe's ratio test (threshold=0.75) filters matches by comparing the 
    distance to the best match versus the second-best match.
    
    • <b>Match Rate</b>: Percentage of original keypoints successfully matched in the 
    transformed image.
    """
    story.append(Paragraph(match_text, styles['BodyText']))
    
    story.append(PageBreak())
    
    # ===== 5. RESULTS AND DISCUSSION =====
    story.append(Paragraph("5. Results and Discussion", styles['SectionHeading']))
    
    # 5.1 Keypoint Count
    story.append(Paragraph("5.1 Keypoint Count Comparison", styles['SubsectionHeading']))
    
    count_text = """
    SIFT consistently detected significantly more keypoints than Harris across all images, 
    with ratios ranging from 2× to 12× more keypoints. This is expected since SIFT operates 
    across multiple scales, detecting features at various sizes, while Harris operates at a 
    single scale.
    """
    story.append(Paragraph(count_text, styles['BodyText']))
    
    # Keypoint count table
    count_data = [
        ['Image', 'Harris', 'SIFT', 'Ratio (SIFT/Harris)'],
        ['building_1', '2,717', '11,083', '4.08×'],
        ['building_2', '835', '6,624', '7.93×'],
        ['building_3', '310', '3,687', '11.89×'],
        ['roma_1', '4,775', '9,859', '2.06×'],
        ['roma_2', '8,412', '30,052', '3.57×']
    ]
    
    count_table = Table(count_data, colWidths=[1.3*inch, 1.2*inch, 1.2*inch, 1.5*inch])
    count_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
    ]))
    story.append(count_table)
    story.append(Paragraph("Table 3: Keypoint count comparison between Harris and SIFT.", styles['Caption']))
    
    # Add comparison bar chart
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task3', 'keypoint_comparison.png'),
        5*inch,
        "Figure 4: Keypoint count comparison across all images.",
        styles
    )
    
    # 5.2 Robustness Results
    story.append(Paragraph("5.2 Robustness Analysis Results", styles['SubsectionHeading']))
    
    robust_results = """
    The robustness analysis revealed distinct strengths for each detector:
    """
    story.append(Paragraph(robust_results, styles['BodyText']))
    
    # Robustness summary table
    robust_data = [
        ['Transformation', 'Winner', 'Harris Min%', 'SIFT Min%', 'Analysis'],
        ['Scale', 'Harris', '42.2%', '24.6%', 'Harris more stable at small scales'],
        ['Rotation', 'SIFT', '89.5%', '100.0%', 'SIFT rotation-invariant by design'],
        ['Blur', 'Harris', '30.5%', '7.8%', 'Harris more robust to blur'],
        ['Noise', 'Tie', '100.0%', '100.0%', 'Both handle noise well'],
        ['Illumination', 'Harris', '100.0%', '53.3%', 'Harris invariant to brightness']
    ]
    
    robust_table = Table(robust_data, colWidths=[1.1*inch, 0.8*inch, 0.9*inch, 0.9*inch, 2*inch])
    robust_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(robust_table)
    story.append(Paragraph("Table 4: Robustness analysis summary (minimum retention percentage).", styles['Caption']))
    
    # Add robustness curves
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task3', 'all_robustness_curves.png'),
        6*inch,
        "Figure 5: Robustness curves showing keypoint retention across all transformations.",
        styles
    )
    
    robust_discussion = """
    <b>Scale Robustness:</b> While Harris shows better minimum retention (42.2% vs 24.6% at 0.5× 
    scale), this metric is somewhat misleading. At larger scales, SIFT performs comparably or 
    better. The key insight is that Harris detects corners at the original scale only, so 
    downscaling loses fine details. SIFT's scale-space approach should theoretically handle 
    scale better, but our metric measures raw count retention, not feature correspondence.
    
    <b>Rotation Robustness:</b> SIFT maintains nearly 100% keypoint count across all rotations 
    due to its explicit orientation assignment mechanism. Harris drops to ~90% because some 
    corners near image boundaries are lost after rotation and cropping.
    
    <b>Blur Robustness:</b> Harris significantly outperforms SIFT under blur (30.5% vs 7.8% at 
    σ=4). This is because SIFT relies on gradient information for both detection and description, 
    which is heavily degraded by blur. Harris's simpler corner criterion is more tolerant.
    
    <b>Noise Robustness:</b> Both detectors show increases in keypoint count with noise, 
    indicating false positive detections. However, neither suffers catastrophic failure, 
    demonstrating reasonable noise tolerance.
    
    <b>Illumination Robustness:</b> Harris maintains 100% retention under illumination changes 
    because corner detection is based on gradient direction, not magnitude. SIFT's scale-space 
    construction is more sensitive to absolute intensity values.
    """
    story.append(Paragraph(robust_discussion, styles['BodyText']))
    
    story.append(PageBreak())
    
    # 5.3 Distribution Results
    story.append(Paragraph("5.3 Distribution Analysis Results", styles['SubsectionHeading']))
    
    dist_results = """
    SIFT demonstrates better spatial coverage than Harris across all images:
    """
    story.append(Paragraph(dist_results, styles['BodyText']))
    
    # Distribution table
    dist_data = [
        ['Image', 'Harris Coverage', 'SIFT Coverage', 'Harris Spread', 'SIFT Spread'],
        ['building_1', '63.0%', '74.0%', '504.9', '508.3'],
        ['building_2', '79.0%', '88.0%', '507.8', '464.8'],
        ['building_3', '47.0%', '85.0%', '514.7', '509.2'],
        ['roma_1', '59.0%', '71.0%', '397.9', '465.2'],
        ['roma_2', '65.0%', '70.0%', '666.0', '694.1'],
        ['Average', '62.6%', '77.6%', '518.2', '528.3']
    ]
    
    dist_table = Table(dist_data, colWidths=[1.2*inch, 1.1*inch, 1.1*inch, 1.1*inch, 1.1*inch])
    dist_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -2), colors.beige),
        ('BACKGROUND', (0, -1), (-1, -1), colors.lightgrey),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
    ]))
    story.append(dist_table)
    story.append(Paragraph("Table 5: Spatial distribution statistics.", styles['Caption']))
    
    # Add coverage comparison
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task3', 'distribution_analysis', 'coverage_comparison.png'),
        5*inch,
        "Figure 6: Image coverage comparison between Harris and SIFT.",
        styles
    )
    
    # Add heatmap example
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task3', 'distribution_analysis', 'building_1_heatmap.png'),
        5.5*inch,
        "Figure 7: Keypoint density heatmaps showing spatial distribution patterns.",
        styles
    )
    
    dist_discussion = """
    SIFT's superior coverage (77.6% vs 62.6% average) is attributed to its multi-scale detection, 
    which finds features across the entire image regardless of local structure size. Harris 
    concentrates keypoints at prominent corners, leaving smooth or edge-only regions without 
    detections. For applications requiring uniform feature distribution (e.g., visual odometry), 
    SIFT provides more comprehensive coverage.
    """
    story.append(Paragraph(dist_discussion, styles['BodyText']))
    
    # 5.4 Matching Results
    story.append(Paragraph("5.4 Matching Analysis Results", styles['SubsectionHeading']))
    
    match_results = """
    Keypoint matching analysis reveals critical insights about feature repeatability:
    """
    story.append(Paragraph(match_results, styles['BodyText']))
    
    # Matching table
    match_data = [
        ['Transformation', 'Harris Avg Match%', 'SIFT Avg Match%', 'Winner'],
        ['Scale', '29.0%', '59.2%', 'SIFT'],
        ['Rotation', '16.9%', '74.5%', 'SIFT'],
        ['Blur', '51.9%', '32.2%', 'Harris'],
        ['Noise', '82.8%', '43.2%', 'Harris'],
        ['Illumination', '93.3%', '73.9%', 'Harris'],
        ['Overall', '53.3%', '57.3%', 'SIFT']
    ]
    
    match_table = Table(match_data, colWidths=[1.4*inch, 1.4*inch, 1.4*inch, 1*inch])
    match_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -2), colors.beige),
        ('BACKGROUND', (0, -1), (-1, -1), colors.lightgrey),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
    ]))
    story.append(match_table)
    story.append(Paragraph("Table 6: Keypoint matching performance under transformations.", styles['Caption']))
    
    # Add matching curves
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task3', 'all_matching_curves.png'),
        6*inch,
        "Figure 8: Matching rate curves across all transformations.",
        styles
    )
    
    # Add match visualization example
    add_image_if_exists(
        story,
        os.path.join(results_dir, 'task3', 'matching_analysis', 'building_1_sift_matches.png'),
        5.5*inch,
        "Figure 9: Example SIFT keypoint matches between original and rotated (30°) image.",
        styles
    )
    
    match_discussion = """
    <b>Scale & Rotation Matching:</b> SIFT dramatically outperforms Harris (59.2% vs 29.0% for 
    scale; 74.5% vs 16.9% for rotation). SIFT's native scale and rotation invariance enables 
    accurate correspondence even under significant geometric transformations. Harris keypoints, 
    computed at Harris locations using SIFT descriptors, cannot compensate for the detector's 
    lack of scale/rotation handling.
    
    <b>Blur & Noise Matching:</b> Harris shows superior matching under blur (51.9% vs 32.2%) 
    and noise (82.8% vs 43.2%). The simpler nature of corner features makes them more 
    repeatable when image quality degrades. SIFT's complex scale-space construction is more 
    susceptible to these distortions.
    
    <b>Illumination Matching:</b> Harris maintains excellent matching (93.3%) under illumination 
    changes, compared to SIFT's 73.9%. This confirms Harris's invariance to brightness scaling.
    
    <b>Overall:</b> SIFT achieves slightly better overall matching (57.3% vs 53.3%) due to 
    its strong performance on geometric transformations, which are common in real-world 
    applications like image stitching and 3D reconstruction.
    """
    story.append(Paragraph(match_discussion, styles['BodyText']))
    
    story.append(PageBreak())
    
    # ===== 6. CONCLUSION =====
    story.append(Paragraph("6. Conclusion", styles['SectionHeading']))
    
    conclusion_text = """
    This comprehensive evaluation of Harris Corner Detector and SIFT Keypoint Detector reveals 
    that each algorithm has distinct strengths suited to different application scenarios:
    
    <b>Harris Corner Detector Advantages:</b>
    • Computationally efficient, suitable for real-time applications
    • More robust to blur and noise degradation
    • Excellent illumination invariance
    • Simple implementation with interpretable parameters
    • Better for controlled environments with fixed camera viewpoints
    
    <b>SIFT Detector Advantages:</b>
    • Scale and rotation invariant, essential for multi-view applications
    • Superior keypoint matching under geometric transformations
    • Better spatial coverage across the image
    • Higher keypoint density for dense reconstruction tasks
    • Better for natural images with varying scales and viewpoints
    
    <b>Recommendations:</b>
    
    For applications requiring <b>geometric invariance</b> (image stitching, panorama creation, 
    3D reconstruction, visual SLAM), SIFT is the preferred choice due to its robust matching 
    under scale and rotation changes.
    
    For applications with <b>controlled conditions</b> (industrial inspection, fixed-camera 
    tracking, real-time corner tracking), Harris provides efficient and reliable detection 
    with better tolerance to image quality degradation.
    
    For <b>hybrid approaches</b>, Harris can be used for initial fast detection, with SIFT 
    descriptors computed at Harris locations for improved matching capability—though this 
    sacrifices scale/rotation invariance.
    
    <b>Future Work:</b> This evaluation could be extended to include modern learned feature 
    detectors (SuperPoint, D2-Net), additional transformations (perspective changes, occlusion), 
    and application-specific metrics (localization accuracy, computational timing).
    """
    story.append(Paragraph(conclusion_text, styles['BodyText']))
    
    # Final summary table
    story.append(Spacer(1, 0.3*inch))
    summary_data = [
        ['Metric', 'Harris', 'SIFT', 'Winner'],
        ['Keypoint Count', 'Lower', 'Higher (2-12×)', 'SIFT'],
        ['Scale Robustness', '42.2%', '24.6%', 'Harris'],
        ['Rotation Robustness', '89.5%', '100%', 'SIFT'],
        ['Blur Robustness', '30.5%', '7.8%', 'Harris'],
        ['Noise Robustness', '100%', '100%', 'Tie'],
        ['Illumination Robustness', '100%', '53.3%', 'Harris'],
        ['Spatial Coverage', '62.6%', '77.6%', 'SIFT'],
        ['Overall Matching', '53.3%', '57.3%', 'SIFT'],
        ['Computational Cost', 'Low', 'High', 'Harris']
    ]
    
    summary_table = Table(summary_data, colWidths=[1.6*inch, 1.2*inch, 1.2*inch, 1*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(summary_table)
    story.append(Paragraph("Table 7: Final comparison summary.", styles['Caption']))
    
    # Build PDF
    doc.build(story)
    print(f"\nReport generated successfully: {output_file}")


if __name__ == "__main__":
    generate_report()