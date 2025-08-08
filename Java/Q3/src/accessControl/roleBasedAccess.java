package accessControl;

public class roleBasedAccess {

    public  String publicInfo = "Info available to all";
    private String privateInfo = "Private info available to some";
    protected String protectedInfo = "Protected info available within package";
    String defaultInfo = "Default info available to some in packages";

    public String getPrivateInfo() {
        return privateInfo;
    }


}
