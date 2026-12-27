type Project = {
  name: string;
  href: string;
  description: React.ReactNode;
  writing?: {
    pieces: { title: string; href: string; date: string }[];
    others: string;
  };
};

const projects: Project[] = [
  {
    name: "UBI Center",
    href: "https://www.ubicenter.org",
    description: (
      <>
        Work with <a href="https://maxghenis.com">Max Ghenis</a> to improve the
        quality of the evidence base on cash transfers as government policy.
      </>
    ),
    writing: {
      pieces: [
        {
          title:
            "Progressive adjustments to the Liberal Democrat UBI Working Group’s reforms",
          href: "https://www.ubicenter.org/progressive-adjustments-lib-dem-working-group",
          date: "June 2021",
        },
      ],
      others: "https://www.ubicenter.org/author/nikhil/",
    },
  },
  {
    name: "PolicyEngine",
    href: "https://policyengine.org",
    description:
      "Co-found PolicyEngine to generalise this capability work to all tax and welfare policy, and improve the frontier of government fiscal policy analysis in the UK and US.",
    writing: {
      pieces: [
        {
          title: "Levying employer National Insurance on pension contributions",
          href: "https://www.policyengine.org/us/research/autumn-budget-2024-employer-nic-pension-contributions",
          date: "October 2024",
        },
      ],
      others:
        "https://www.policyengine.org/us/research?authors=nikhil-woodruff",
    },
  },
  {
    name: "No10 Data Science",
    href: "https://fellows.ai.gov.uk",
    description:
      "Integrate this capability into the centre of UK government, and make similar levels of capability improvements in related fields.",
  },
];

export default function Home() {
  return (
    <main>
      <h1>Nikhil Woodruff</h1>
      <p className="intro">
        I have built (mostly open-source) models of public policy and the economy.
      </p>
      <ul>
        {projects.map(({ name, href, description, writing }) => (
          <li key={name}>
            <h2>
              <a href={href}>{name}</a>
            </h2>
            <p>{description}</p>
            {writing && (
              <div className="writing">
                {writing.pieces.map(({ title, href, date }, i) => (
                  <div key={href}>
                    <a href={href}>{title}</a>
                    <p>
                      {date}
                      {i === writing.pieces.length - 1 && (
                        <>
                          , and <a href={writing.others}>others</a>
                        </>
                      )}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </li>
        ))}
      </ul>
    </main>
  );
}
