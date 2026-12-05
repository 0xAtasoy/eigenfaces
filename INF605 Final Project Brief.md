# **INF605 Final Project Brief** 

## **Overview** 

Your group studies one classic image processing paper, presents its theory in Week 13 and implements it in Python for Week 14. The two parts together make up 65% of your course <u>grade.</u> 

|Part|Week|What you deliver|Weight|
|---|---|---|---|
|Presentation|13|The theory of your<br>paper, explained to<br>the class|25%|
|Final project|14|Your own Python<br>implementation of the<br>paper, with<br>experiments and a live<br>demo|<br>40%|



Start the implementation as soon as your group has its paper. Do not wait until the presentation is done. 

## **Groups and papers** 

Groups have 3 to 5 members, and every group works on a different paper. Sign up in the <u>project sign-up sheet</u> by the end of Week 6 (25.10.2026). 

- The sheet has 17 group slots, and each slot comes with its own paper: Group 1 works on paper 1, Group 2 on paper 2, and so on. The Papers tab describes all 17. 

- Agree on your members first. Then choose a free group whose paper you want and write one student per row: full name, student ID and the e-mail you use in Google Classroom. 

- Member 1 is the contact person of the group. 

- Each student joins one group only. A student ID entered twice turns red in the sheet. 

- Do not insert, delete or move rows. To leave a group, clear your own cells. 

- Right after sign-up, create one GitHub repository for your group. Enter its link and every member's GitHub username in the Repositories tab of the sign-up sheet. The instructor must be able to open the repository: if it is private, add the instructor (batuhanhangun on GitHub) as a collaborator. 

## **Timeline** 

You have about eight weeks between sign-up and the final demo, so plan your work across them. 

|Week|Milestone|
|---|---|
|5|Project announced|
|6|Groups and papers fixed (sign-up deadline 25.10.2026)|
|6 to 14|Reading and implementation|
|8|Midterm exam|
|10|Progress check|
|13|**Presentations (25%)**|
|14|**Final project and demo (40%)**|



In Week 10 each group shows the instructor its progress in a short report (1 to 2 pages): what works, what is left, the problems you hit and your plan until Week 14. By then your test images should load and the first step of the method should run. Upload the report to Google Drive, share it with the instructor and paste its link in your group's row on the Progress check tab of the sign-up sheet. 

## **Week 13: presentation** 

Explain the theory of your paper so that your classmates understand what problem it solves and how the method works. Each group has 8 minutes, followed by 2 minutes of questions. Cover these points: 

1. The problem the paper solves, and why simpler methods are not enough. 

2. The background from the course and the book that the method builds on. 

3. The method step by step, with its key equations explained in your own words. 

4. The main results the authors report. 

5. Your implementation plan and, if you have them, your first results. 

Rules: 

- Every member presents a part of the talk. 

- Questions may be directed to any member, not only the speaker. 

- Submit your slides as a PDF on Google Classroom before the Week 13 session. 

## **Week 14: final project** 

Implement the method of your paper yourselves in Python and show that it works. Submit everything on Google Classroom before the Week 14 session, then run a live demo in class. Your notebook must show: 

1. Your implementation of the method, step by step, with short explanations in Markdown cells. 

2. At least one result from the paper, reproduced as closely as you can. 

3. Experiments on your own images, including the effect of the method's main parameters. 

4. A comparison with the library function listed for your paper in the Papers tab, where one exists. 

What to submit: 

- A final report (PDF) that describes the method, your results and which member did what, and discloses your use of AI tools in detail: each tool, the parts of the work it helped with and the prompts you gave, or a statement that you used none. 

- The link to your group's GitHub repository, also written on the report's first page. The repository contains: 

   - a Jupyter notebook that runs from top to bottom without errors; 

   - a requirements.txt with the packages you used; 

   - the test images you used, or a download link if the data is large. 

### **Library rule** 

You write the method; libraries only provide general tools. 

- **Allowed:** NumPy, SciPy and Matplotlib; reading, writing and displaying images; color space conversion; general convolution (for example cv2.filter2D); linear algebra 

   - (np.linalg); sorting and data structures; quality measures such as PSNR and SSIM; and any helper the Papers tab allows for your paper. 

- **Not allowed:** any function that implements your paper's method or one of its named steps. The library version of your method may only be used to compare results. 

- If you are not sure whether a function is allowed, ask before you use it. 

### **Demo** 

Each group runs its notebook live in Week 14 and answers questions about the code. Any member may be asked to explain any function. 

## **Grading** 

Both parts are graded per group, and a member with no commits in the repository, or who cannot explain the group's work, may receive a lower individual grade. 

|Part|Criterion|Share of the part|
|---|---|---|
|Presentation (25%)|Correct understanding of the<br>theory|40%|
|Presentation (25%)|Clear structure and<br>explanation|30%|
|Presentation (25%)|Slides and figures|15%|
|Presentation (25%)|Answers to questions|15%|
|Final project (40%)|Correct implementation,<br>written without forbidden<br>library functions|40%|
|Final project (40%)|Reproduced result,<br>experiments and library<br>comparison|25%|
|Final project (40%)|Clear report and notebook,<br>readable code|15%|
|Final project (40%)|Live demo and answers to<br>questions|20%|




Eigenfaces (Turk & Pentland, 1991)
PCA with the paper's small-matrix trick, recognition on the AT&T faces, face detection by distance from face space.
Principal components; minimum-distance classification
